"""
Matched FP8 attention against an FP32 reference at the Qwen3.5 4K training shapes.
"""

import pytest
import torch

from pithtrain.kernels import delta_matching_bwd, delta_matching_fwd, delta_matching_supported
from pithtrain.operators.delta_matching import delta_matching_attn_func
from tests.kernels.cases import params, seed_of
from tests.kernels.common import flash_attn_memoize_reference, randn, rel_l2


def is_qwen35_4k(case):
    axes = case["axes"]
    return (
        case["model"].startswith("qwen3.5-")
        and axes["kind"] == "dense"
        and axes["Sq"] == 4096
    )


@pytest.mark.parametrize("case", params("delta_matching", is_qwen35_4k))
def test_delta_matching(case):
    axes = case["axes"]
    batch, sequence, dim = (axes[key] for key in ("B", "Sq", "D"))
    assert delta_matching_supported(dim, sequence)
    heads, kv_heads = axes["Hq"], axes["Hkv"]
    rng = torch.Generator(device="cuda").manual_seed(seed_of(case))
    q, k, v = [
        randn(rng, batch, sequence, count, dim).requires_grad_()
        for count in (heads, kv_heads, kv_heads)
    ]
    grad = randn(rng, batch, heads, sequence, dim).transpose(1, 2)
    result, *state = delta_matching_fwd(q, k, v)
    actual = (result, *delta_matching_bwd(grad, tuple(state)))

    compiled = torch.compile(delta_matching_attn_func, backend="aot_eager", fullgraph=True)
    output = compiled(q, k, v)
    for found, expected in zip(
        (output, *torch.autograd.grad(output, (q, k, v), grad)), actual, strict=True
    ):
        torch.testing.assert_close(found, expected, rtol=0, atol=0)

    refs = [
        flash_attn_memoize_reference(
            q[b].detach(), k[b].detach(), v[b].detach(), dim**-0.5, True, dout=grad[b]
        )
        for b in range(batch)
    ]
    for name, found, bound in zip(("out", "dq", "dk", "dv"), actual, (0.08, 0.12, 0.12, 0.08)):
        expected = torch.stack([ref[name] for ref in refs])
        assert found.dtype == torch.bfloat16 and found.shape == expected.shape
        assert (error := rel_l2(found, expected)) < bound, f"{name}: {error:.5f}"
