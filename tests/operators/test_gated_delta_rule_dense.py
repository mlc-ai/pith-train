"""
Test the dense gated delta rule custom ops (pithtrain::gated_delta_rule_dense_fwd / _bwd) at the
Qwen3.5 geometry, H = 16 key heads over HV = 32 value heads, where they run the pinned kernels:

- under torch.compile with a symbolic sequence length, against the fp32 token-by-token recurrence,
  the key-head gradients summed over each group by the expand's backward, at aligned lengths and
  lengths that are not a multiple of 64 (the kernels' ragged variants) in alternation;
- no recompilation across sequence lengths, aligned or ragged;
- the fakes against the real ops (shapes, dtypes, strides) with torch.library.opcheck;
- batch 2 and 3 through gated_delta_rule, folded into the heads before the key-head repeat onto the
  pinned kernels (batch 1, H 16 b / HV 32 b), against the same recurrence;
- other key / value head groupings (Qwen3.5-122B-A10B's 16 key heads over 64 value heads, batched
  and ragged, groups of 3, one value head per key head) against the recurrence where the kernels
  take them (on SM90), raising ValueError where they do not;
- geometries no kernel covers, also batched, raising ValueError; a supported one given as strided
  views taking the pinned path against the recurrence.
"""

import pytest
import torch
import torch.nn.functional as F

from pithtrain.kernels import gated_delta_rule_pinned_supported
from pithtrain.operators.gated_delta_rule import (
    dense_bwd,
    dense_fwd,
    dense_gated_delta_rule,
    gated_delta_rule,
)

H, HV, D = 16, 32, 128


def make_inputs(S: int, seed: int = 0, B: int = 1) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=gen)

    q = F.normalize(randn(B, S, H, D), dim=-1).to(torch.bfloat16)
    k = F.normalize(randn(B, S, H, D), dim=-1).to(torch.bfloat16)
    v = randn(B, S, HV, D).to(torch.bfloat16)
    a_log = torch.log(torch.rand(HV, device="cuda", generator=gen) * 16)
    g = -a_log.exp() * F.softplus(randn(B, S, HV) + 1.0)
    beta = randn(B, S, HV).to(torch.bfloat16).sigmoid()
    do = randn(B, S, HV, D).to(torch.bfloat16)
    return q, k, v, g, beta, do


def available() -> bool:
    if not torch.cuda.is_available():
        return False
    q, k, v, g, beta, _ = make_inputs(64)
    return gated_delta_rule_pinned_supported(q, k, v, g, beta)


pytestmark = pytest.mark.skipif(not available(), reason="no pinned dense path on this device")


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum()
    return float(1 - 2 * (x * y).sum() / denom) if denom > 0 else 0.0


@pytest.mark.parametrize("target", ["layer", "linear_attn", "self_attn", "mlp"])
def test_selective_checkpoint_replay(monkeypatch, target):
    """
    Check that selective checkpoint replay reruns the requested dense submodule and preserves the
    loss and parameter gradients.
    """
    from functools import partial

    from torch.distributed._composable import checkpoint
    from torch.utils.checkpoint import create_selective_checkpoint_contexts
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from pithtrain.contexts import distributed, training
    from pithtrain.models.qwen35 import Qwen35TextModel
    from pithtrain.operators import flash_attn_v4
    from pithtrain.operators.linear import BF16Linear

    monkeypatch.setattr(distributed, "cp_size", 1, raising=False)
    monkeypatch.setattr(training, "Linear", BF16Linear, raising=False)
    monkeypatch.setattr(training, "fp8", False, raising=False)
    monkeypatch.setattr(training, "fp8_attention", False, raising=False)
    monkeypatch.setattr(
        flash_attn_v4, "_flash_attn_bwd", partial(flash_attn_v4._flash_attn_bwd, deterministic=True)
    )
    # The recurrence output and residual have equal widths, as in Qwen3.5-9B.
    config = Qwen3_5TextConfig(
        hidden_size=512, intermediate_size=1024, num_hidden_layers=2, vocab_size=1024,
        layer_types=["full_attention" if target == "self_attn" else "linear_attention"] * 2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128,
        linear_value_head_dim=128, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        max_position_embeddings=512, rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
        tie_word_embeddings=False,
    )  # fmt: skip
    torch.manual_seed(1234)
    model = Qwen35TextModel(config).to(device="cuda", dtype=torch.bfloat16)
    tokens = torch.randint(config.vocab_size, (2, 512), device="cuda")
    reference = model(tokens).float().square().mean()
    expected = torch.autograd.grad(reference, tuple(model.parameters()))

    ops = torch.ops.pithtrain
    saved = [torch.ops.aten.mm.default, torch.ops.aten.addmm.default,
             ops.gated_delta_rule_dense_fwd.default, ops.flash_attn4_mha_fwd.default]  # fmt: skip
    selective = partial(create_selective_checkpoint_contexts, saved)
    calls = []
    for layer in model.layers:
        module = layer if target == "layer" else getattr(layer, target)
        module.register_forward_pre_hook(lambda *_: calls.append(None))
        checkpoint(module, context_fn=selective, preserve_rng_state=False)
    loss = model(tokens).float().square().mean()
    gradients = torch.autograd.grad(loss, tuple(model.parameters()))
    assert len(calls) == 2 * len(model.layers)
    torch.testing.assert_close(loss, reference, rtol=0, atol=0)
    for (name, _), got, want in zip(model.named_parameters(), gradients, expected, strict=True):
        assert calc_diff(got, want) < 5e-5, name


def naive_gdr(q, k, v, g, beta):
    """
    The fp32 recurrence on key heads repeated to the value heads (q / k (B, T, H, D)), so autograd
    sums the per-value-head gradients of each group into the key heads.
    """
    q, k = (x.repeat_interleave(HV // H, dim=2) for x in (q, k))
    state = q.new_zeros(q.shape[0], HV, D, D)
    out = []
    for t in range(q.shape[1]):
        state = state * g[:, t].exp()[..., None, None]
        u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state))
        state = state + k[:, t][..., :, None] * u[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * D**-0.5, state))
    return torch.stack(out, 1)


def test_compiled_against_recurrence_without_recompiles() -> None:
    torch._dynamo.reset()
    compiled = torch.compile(dense_gated_delta_rule, dynamic=True, fullgraph=True)
    for step, S in enumerate((256, 63, 64, 65, 1000, 1024, 512)):
        q, k, v, g, beta, do = make_inputs(S, seed=S)
        leaves = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
        if step >= 1:
            torch.compiler.set_stance("fail_on_recompile")
        try:
            out = compiled(*leaves)
            out.backward(do)
        finally:
            torch.compiler.set_stance("default")
        refs = [x.detach().float().requires_grad_() for x in (q, k, v, g, beta)]
        ref = naive_gdr(*refs)
        ref.backward(do.float())
        assert out.shape == v.shape and out.dtype == torch.bfloat16
        assert calc_diff(out, ref) < 1e-4, f"S={S} out"
        for name, leaf, ref_leaf in zip(("dq", "dk", "dv", "dg", "dbeta"), leaves, refs):
            assert leaf.grad.shape == leaf.shape and leaf.grad.dtype == leaf.dtype, name
            diff = calc_diff(leaf.grad, ref_leaf.grad)
            assert diff < 1e-3, f"S={S} {name}: calc_diff {diff:.2e}"


@pytest.mark.parametrize("S", [256, 1024])
def test_fakes_match_the_ops(S: int) -> None:
    q, k, v, g, beta, do = make_inputs(S)
    qe, ke = (x.unsqueeze(3).expand(1, S, H, HV // H, D) for x in (q, k))
    o, g_cum, A = dense_fwd(qe, ke, v, g, beta)
    checks = ("test_schema", "test_faketensor")
    torch.library.opcheck(
        torch.ops.pithtrain.gated_delta_rule_dense_fwd.default,
        (qe, ke, v, g, beta),
        test_utils=checks,
    )
    torch.library.opcheck(
        torch.ops.pithtrain.gated_delta_rule_dense_bwd.default,
        (qe, ke, v, g_cum, beta, A, do),
        test_utils=checks,
    )
    grads = dense_bwd(qe, ke, v, g_cum, beta, A, do)
    for got, like in zip(grads, (qe, ke, v, g_cum, beta)):
        assert got.shape == like.shape and got.dtype == like.dtype and got.is_contiguous()


def spy_pinned(monkeypatch: pytest.MonkeyPatch) -> list:
    """
    Record the (key heads, value heads) of every pinned forward the operator launches.
    """
    import pithtrain.operators.gated_delta_rule as op

    seen, forward = [], op.chunk_gdr_fwd_pinned

    def recording(q, k, v, g, beta):
        seen.append((q.shape[0], k.shape[2], v.shape[2]))
        return forward(q, k, v, g, beta)

    monkeypatch.setattr(op, "chunk_gdr_fwd_pinned", recording)
    return seen


@pytest.mark.parametrize("B,S", [(2, 192), (3, 64), (3, 1000)])
def test_batch_folds_onto_the_pinned_kernels(
    monkeypatch: pytest.MonkeyPatch, B: int, S: int
) -> None:
    """
    A batch folds into the heads before the key-head repeat: the pinned kernels see batch 1 at H
    16 B / HV 32 B (never q / k repeated to HV), and the output and the five gradients match the
    per-sample fp32 recurrence.
    """
    q, k, v, g, beta, do = make_inputs(S, seed=7, B=B)
    assert not gated_delta_rule_pinned_supported(q, k, v, g, beta)
    seen = spy_pinned(monkeypatch)
    leaves = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
    out = gated_delta_rule(*leaves)
    out.backward(do)
    assert seen == [(1, H * B, HV * B)], seen
    refs = [x.detach().float().requires_grad_() for x in (q, k, v, g, beta)]
    ref = naive_gdr(*refs)
    ref.backward(do.float())
    assert out.shape == v.shape
    assert calc_diff(out, ref) < 1e-4
    for name, leaf, ref_leaf in zip(("dq", "dk", "dv", "dg", "dbeta"), leaves, refs):
        assert leaf.grad.shape == leaf.shape, name
        diff = calc_diff(leaf.grad, ref_leaf.grad)
        assert diff < 1e-3, f"{name}: calc_diff {diff:.2e}"


def test_repeat_before_fold_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The fold-order check has power: q / k repeated to HV before the fold (the old CP order) reach
    the kernels as H == HV, which the assertion above rejects.
    """
    q, k, v, g, beta, _ = make_inputs(64, seed=7, B=3)
    seen = spy_pinned(monkeypatch)
    q, k = (x.repeat_interleave(HV // H, dim=2) for x in (q, k))
    gated_delta_rule(q, k, v, g, beta)
    assert (1, H * 3, HV * 3) not in seen, seen


def general_inputs(
    B: int, S: int, H: int, HV: int, K: int, V: int, seed: int
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=gen)

    q = F.normalize(randn(B, S, H, K), dim=-1).to(torch.bfloat16)
    k = F.normalize(randn(B, S, H, K), dim=-1).to(torch.bfloat16)
    v = randn(B, S, HV, V).to(torch.bfloat16)
    g = -F.softplus(randn(B, S, HV) + 1.0)
    beta = randn(B, S, HV).to(torch.bfloat16).sigmoid()
    return q, k, v, g, beta, randn(B, S, HV, V).to(torch.bfloat16)


def general_recurrence(q, k, v, g, beta):
    """
    The fp32 recurrence at any geometry (key heads repeated to the value heads).
    """
    groups = v.shape[2] // q.shape[2]
    q, k = (x.repeat_interleave(groups, dim=2) for x in (q, k))
    state = q.new_zeros(q.shape[0], v.shape[2], q.shape[-1], v.shape[-1])
    out = []
    for t in range(q.shape[1]):
        state = state * g[:, t].exp()[..., None, None]
        u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state))
        state = state + k[:, t][..., :, None] * u[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * q.shape[-1] ** -0.5, state))
    return torch.stack(out, 1)


def to_dtypes(case: str, q, k, v, g, beta):
    if case == "fp32 beta":
        beta = beta.float()
    if case == "fp32 q / k / v":
        q, k, v = q.float(), k.float(), v.float()
    if case == "non-contiguous q / k / v":
        q, k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v))
    return q, k, v, g, beta


# (B, S, H, HV, K, V): geometries no kernel covers, plus a supported one given as strided views.
REJECTED_CASES = {
    "batch 2, key dim 64": (2, 192, 16, 32, 64, 128),
    "more key heads than value heads": (1, 192, 32, 16, 128, 128),
    "key heads not dividing value heads": (2, 192, 12, 32, 128, 128),
    "key dim 64": (1, 192, 16, 32, 64, 128),
    "value dim 64": (1, 192, 16, 32, 128, 64),
    "fp32 beta": (1, 192, 16, 32, 128, 128),
    "fp32 q / k / v": (1, 192, 16, 32, 128, 128),
}


@pytest.mark.parametrize("case", list(REJECTED_CASES))
def test_rejected_geometries_raise(case: str) -> None:
    """
    gated_delta_rule on a geometry or dtype no kernel covers raises ValueError naming the covered
    geometry, before launching anything.
    """
    q, k, v, g, beta, _ = general_inputs(*REJECTED_CASES[case], seed=11)
    q, k, v, g, beta = to_dtypes(case, q, k, v, g, beta)
    assert not gated_delta_rule_pinned_supported(q, k, v, g, beta), case
    with pytest.raises(ValueError, match="Qwen3.5's Gated DeltaNet geometry"):
        gated_delta_rule(q, k, v, g, beta)


# (B, S, H, HV): key / value head groupings beyond Qwen3.5-35B-A3B's 16 / 32.
GROUPED_CASES = {
    "122B heads": (1, 2048, 16, 64),
    "122B heads, ragged": (1, 1000, 16, 64),
    "122B heads, batch 2": (2, 192, 16, 64),
    "48 value heads": (1, 192, 16, 48),
    "batch 3, 96 value heads over 32 key heads": (3, 64, 32, 96),
    "16 value heads": (1, 192, 16, 16),
}


@pytest.mark.parametrize("case", list(GROUPED_CASES))
def test_grouped_heads_against_recurrence(case: str) -> None:
    """
    gated_delta_rule at another key / value head grouping: output and gradients against the fp32
    recurrence where the kernels take the grouping, ValueError (before launching anything) where
    they do not.
    """
    B, S, H, HV = GROUPED_CASES[case]
    q, k, v, g, beta, do = general_inputs(B, S, H, HV, D, D, seed=13)
    if not gated_delta_rule_pinned_supported(*(x[:1].contiguous() for x in (q, k, v, g, beta))):
        with pytest.raises(ValueError, match="Qwen3.5's Gated DeltaNet geometry"):
            gated_delta_rule(q, k, v, g, beta)
        return
    leaves = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
    out = gated_delta_rule(*leaves)
    out.backward(do)
    refs = [x.detach().float().requires_grad_() for x in (q, k, v, g, beta)]
    ref = general_recurrence(*refs)
    ref.backward(do.float())
    assert out.shape == v.shape
    assert calc_diff(out, ref) < 1e-4, f"out calc_diff {calc_diff(out, ref):.2e}"
    for name, leaf, ref_leaf in zip(("dq", "dk", "dv", "dg", "dbeta"), leaves, refs):
        assert leaf.grad.shape == leaf.shape, name
        diff = calc_diff(leaf.grad, ref_leaf.grad)
        assert diff < 1e-3, f"{name} calc_diff {diff:.2e}"


def test_strided_views_take_the_pinned_path() -> None:
    """
    A supported geometry given as strided views runs the pinned kernels after the operator's own
    contiguous copy: output and gradients against the fp32 recurrence.
    """
    q, k, v, g, beta, do = general_inputs(1, 192, 16, 32, 128, 128, seed=11)
    q, k, v, g, beta = to_dtypes("non-contiguous q / k / v", q, k, v, g, beta)
    leaves = [x.detach().clone().requires_grad_() for x in (q, k, v, g, beta)]
    out = gated_delta_rule(*leaves)
    out.backward(do.to(out.dtype))
    refs = [x.detach().float().requires_grad_() for x in (q, k, v, g, beta)]
    ref = general_recurrence(*refs)
    ref.backward(do.float())
    assert out.shape == ref.shape
    assert calc_diff(out, ref) < 1e-4, f"out calc_diff {calc_diff(out, ref):.2e}"
    for name, leaf, ref_leaf in zip(("dq", "dk", "dv", "dg", "dbeta"), leaves, refs):
        assert leaf.grad.shape == leaf.shape and leaf.grad.dtype == leaf.dtype, name
        diff = calc_diff(leaf.grad, ref_leaf.grad)
        assert diff < 1e-3, f"{name} calc_diff {diff:.2e}"
