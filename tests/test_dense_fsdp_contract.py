"""Exercise framework sharding, gradient accumulation and validation on two CPU ranks."""

from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig


def check_gradients(rank, world_size, rendezvous):
    """
    Check dense FSDP2 sharding, gradients, optimizer state, tied weights and configuration
    validation on one CPU worker rank.
    """
    with (
        patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        patch("torch.cuda.current_device", return_value=0),
        patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=132),
        ),
    ):
        from pithtrain.models import qwen35
        from pithtrain.modules import training as training_module
        from pithtrain.modules.wgrad_accumulation import install_wgrad_accumulation
        from pithtrain.operators.linear import BF16Linear, wgrad_accumulate_library

    from pithtrain.contexts import distributed, training

    class Decoder(nn.Module):
        """
        A BF16 decoder fixture with an unused projection and a repeated weight use in the first
        layer.
        """

        def __init__(self, config, idx):
            """
            Build the used and unused projections and record whether this is the first layer.
            """
            super().__init__()
            self.linear = BF16Linear(config.hidden_size, config.hidden_size, bias=False)
            self.unused = BF16Linear(config.hidden_size, config.hidden_size, bias=False)
            self.idx = idx

        def forward(self, hidden, rotary):
            """
            Project hidden states and reuse the same projection in a residual branch for the first
            layer.
            """
            hidden = self.linear(hidden)
            return hidden + self.linear(hidden) if self.idx == 0 else hidden

    def cpu_accumulate(main_grad, a, b, lazy=False):
        """
        Provide a CPU reference that allocates a released main_grad buffer and adds the FP32 matrix
        product in place.
        """
        storage = main_grad.untyped_storage()
        if storage.nbytes() == 0:
            storage.resize_(main_grad.numel() * main_grad.element_size())
            main_grad.zero_()
        main_grad.addmm_(a.float(), b.float())

    wgrad_accumulate_library.impl("wgrad_accumulate_", cpu_accumulate, "CPU")
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        distributed.device = torch.device("cpu")
        distributed.dp_size = world_size
        distributed.pp_size = distributed.cp_size = distributed.ep_size = 1
        distributed.cp_group = None
        config = Qwen3_5TextConfig(
            hidden_size=8,
            vocab_size=8,
            num_hidden_layers=3,
            layer_types=["full_attention"] * 3,
            head_dim=8,
            tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
        )
        cfg = training_module.TrainingCfg()
        cfg.model = Path("unused")
        cfg.sequence_length = 4

        def groups(module):
            """
            Return the FSDP parameter groups registered for a module.
            """
            return fully_shard.state(module)._fsdp_param_groups

        def prepare(model, *, reshard=False):
            """
            Apply the public dense recipe layout to the CPU fixture.
            """
            bf16, fp32 = torch.bfloat16, torch.float32
            mp = MixedPrecisionPolicy(
                param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=False
            )
            for layers in (model.layers[:2], model.layers[2:]):
                if layers:
                    fully_shard(
                        list(layers), mesh=mesh, mp_policy=mp, reshard_after_forward=reshard
                    )
            if not config.tie_word_embeddings:
                fully_shard(
                    model.embed_tokens, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard
                )
                fully_shard(model.lm_head, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)
            fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=False)

        def setup_legacy(reshard):
            """
            Build the manually sharded CPU reference model for the selected forward reshard policy.
            """
            with torch.device("meta"):
                model = qwen35.Qwen35TextModel(config)
            mp = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
            )
            for layers in (list(model.layers[:2]), list(model.layers[2:])):
                fully_shard(layers, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)
            for edge in (model.embed_tokens, model.lm_head):
                fully_shard(edge, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)
            fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=False)
            for module in model.modules():
                if isinstance(module, FSDPModule):
                    module.set_gradient_divide_factor(1.0)
            model.to_empty(device="cpu")
            model.rotary_emb = training_module.Qwen35MoeRotaryEmbedding(config)
            training_module.init_dense_weights(model, config, cfg)
            install_wgrad_accumulation(model, lazy=True)
            return model

        def run(model, optimizer, steps, n_microbatches, *, defer_sync):
            """
            Run training steps with rank-local token counts and return local gradients before
            normalization and after clipping.
            """
            results = []
            for step in range(steps):
                for mb in range(n_microbatches):
                    if defer_sync:
                        last = mb + 1 == n_microbatches
                        model.set_reshard_after_backward(last)
                        model.set_requires_gradient_sync(last)
                    tokens = (torch.arange(4)[None, :] + rank + mb + step) % config.vocab_size
                    logits = model(tokens)
                    logits[:, : (2 if rank == 0 else 4)].float().square().sum().backward()
                grads = [p.grad.to_local().clone() for p in model.parameters()]
                count = torch.tensor(n_microbatches * (2 if rank == 0 else 4))
                dist.all_reduce(count)
                for p in model.parameters():
                    p.grad.div_(count)
                torch.nn.utils.clip_grad_norm_(tuple(model.parameters()), 1.0)
                scaled = [p.grad.to_local().clone() for p in model.parameters()]
                optimizer.step()
                results.append((grads, scaled))
                if step + 1 < steps:
                    optimizer.zero_grad(set_to_none=True)
            return results

        def check_tied_weights():
            """
            Check tied embedding and output weights share one FSDP gradient buffer, match FP32
            reference accumulation and stay tied across checkpoint load.
            """
            from torch.nn import functional as F

            from pithtrain.modules.checkpoint import CheckpointState

            config.num_hidden_layers = 0
            config.layer_types = []
            config.tie_word_embeddings = True
            cfg.hf_import_path = cfg.model
            cfg.prepare = prepare
            training_module.setup_model(cfg)
            model = training.model
            assert model.embed_tokens.weight is model.lm_head.weight
            assert model.embed_tokens.main_grad is model.lm_head.main_grad
            assert not isinstance(model.embed_tokens, FSDPModule)
            assert not isinstance(model.lm_head, FSDPModule)
            (root,) = groups(model)
            assert sum(p.sharded_param is model.embed_tokens.weight for p in root.fsdp_params) == 1

            def plain_embedding(model):
                """
                Install a plain embedding in the reference model while preserving the tied weight
                parameter.
                """
                embed = nn.Embedding(config.vocab_size, config.hidden_size, device="meta")
                embed.weight = model.embed_tokens.weight
                model.embed_tokens = embed
                prepare(model)

            cfg.prepare = plain_embedding
            training_module.setup_model(cfg)
            legacy = training.model
            cfg.prepare = None
            cfg.hf_import_path = None
            generator = torch.Generator().manual_seed(314)
            weight = torch.randn((config.vocab_size, config.hidden_size), generator=generator)
            with torch.no_grad():
                for replica in (model, legacy):
                    replica.set_force_sum_reduction_for_comms(True)
                    replica.embed_tokens.weight.to_local().copy_(weight.chunk(world_size)[rank])
                    replica.norm.weight.to_local().zero_()

            weight = weight.bfloat16()
            reference = torch.zeros_like(weight, dtype=torch.float32)
            for mb in range(4):
                tokens = torch.tensor([[rank, rank, mb, mb]])
                n_valid = 2 if rank == 0 else 4
                for replica in (model, legacy):
                    replica.set_reshard_after_backward(mb == 3)
                    replica.set_requires_gradient_sync(mb == 3)
                    output = replica(tokens)
                    output[:, :n_valid].float().square().sum().backward()
                if mb == 0:
                    assert legacy.embed_tokens.weight.dtype == torch.bfloat16
                    assert legacy.embed_tokens.weight.grad.dtype == torch.float32
                    assert model.embed_tokens.weight.grad is None

                embedded = F.embedding(tokens, weight).requires_grad_()
                hidden = embedded.float()
                hidden = (
                    hidden
                    * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + config.rms_norm_eps)
                ).bfloat16()
                logits = F.linear(hidden, weight)
                loss = logits[:, :n_valid].float().square().sum()
                dlogits, dembedding = torch.autograd.grad(loss, (logits, embedded))
                reference.addmm_(dlogits.flatten(0, 1).T.float(), hidden.flatten(0, 1).float())
                reference.index_add_(0, tokens.flatten(), dembedding.flatten(0, 1).float())

            dist.all_reduce(reference)
            actual = model.embed_tokens.weight.grad.full_tensor()
            old = legacy.embed_tokens.weight.grad.full_tensor()
            torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
            assert not torch.equal(old, reference)
            assert model.embed_tokens.weight is model.lm_head.weight

            optimizers = [torch.optim.AdamW(replica.parameters()) for replica in (model, legacy)]
            for optimizer in optimizers:
                optimizer.step()
            state = CheckpointState(model, (optimizers[0],), ())
            legacy_state = CheckpointState(legacy, (optimizers[1],), ()).state_dict()
            assert set(legacy_state["model"]) == {"embed_tokens.weight", "norm.weight"}
            assert set(legacy_state["optimizer"]["state"]) == set(legacy_state["model"])
            legacy_state["model"]["lm_head.weight"] = legacy_state["model"]["embed_tokens.weight"]
            state.load_state_dict(legacy_state)
            assert model.embed_tokens.weight is model.lm_head.weight
            torch.testing.assert_close(
                model.embed_tokens.weight.to_local(), legacy.embed_tokens.weight.to_local()
            )

        with (
            patch.object(training_module.AutoConfig, "from_pretrained", return_value=config),
            patch.object(qwen35, "Qwen35DecoderLayer", Decoder),
            patch(
                "torch.distributed.fsdp._fully_shard._fully_shard._init_default_mesh",
                return_value=mesh,
            ),
        ):
            for reshard in (False, True):
                cfg.prepare = partial(prepare, reshard=reshard)
                for n_microbatches in (1, 3):
                    training_module.setup_model(cfg)
                    model = training.model
                    legacy = setup_legacy(reshard)
                    for module in (*model.modules(), *legacy.modules()):
                        if isinstance(module, FSDPModule):
                            module.set_force_sum_reduction_for_comms(True)
                    assert groups(model.layers[0]) == groups(model.layers[1])
                    assert groups(model.layers[0]) != groups(model.layers[2])
                    for module in (model.embed_tokens, model.lm_head, *model.layers):
                        (group,) = groups(module)
                        assert group._reshard_after_forward is reshard
                        assert group.fsdp_params[0].mp_policy.param_dtype == torch.bfloat16
                        assert group.fsdp_params[0].mp_policy.reduce_dtype == torch.float32
                        assert not group.fsdp_params[0].mp_policy.cast_forward_inputs
                    (root_group,) = groups(model)
                    assert not root_group._reshard_after_forward
                    for p, ref in zip(model.parameters(), legacy.parameters(), strict=True):
                        assert p.placements == (Shard(0),)
                        assert p.device_mesh.size() == world_size
                        torch.testing.assert_close(p.to_local(), ref.to_local(), atol=0, rtol=0)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
                    ref_optim = torch.optim.AdamW(legacy.parameters(), lr=0.01, foreach=False)

                    before = run(legacy, ref_optim, 2, n_microbatches, defer_sync=not reshard)
                    after = run(
                        model, optimizer, 2, n_microbatches, defer_sync=training.defer_gradient_sync
                    )
                    torch.testing.assert_close(after, before, atol=0, rtol=0)
                    for p, ref in zip(model.parameters(), legacy.parameters(), strict=True):
                        torch.testing.assert_close(p.to_local(), ref.to_local(), atol=0, rtol=0)
                        torch.testing.assert_close(
                            optimizer.state[p], ref_optim.state[ref], atol=0, rtol=0
                        )

            def reshard_embedding(model):
                """
                Reshard the embedding while the decoder keeps its weights gathered.
                """
                prepare(model)
                model.embed_tokens.set_reshard_after_forward(True)

            cfg.prepare = reshard_embedding
            training_module.setup_model(cfg)
            assert training.defer_gradient_sync

            check_tied_weights()

            cfg.prepare = None
            with pytest.raises(ValueError, match="training.prepare=None"):
                training_module.setup_model(cfg)
            cfg.prepare = prepare
            with patch.object(distributed, "pp_size", 2):
                cfg.prepare = None
                with pytest.raises(ValueError, match="tie_word_embeddings=True"):
                    training_module.setup_model(cfg)
            cfg.prepare = prepare

            def skip_sharding(model):
                """
                Leave the root unsharded.
                """

            cfg.prepare = skip_sharding
            with pytest.raises(
                ValueError, match="training.prepare must call fully_shard on the model itself"
            ):
                training_module.setup_model(cfg)

            def bf16_reduction(model):
                """
                Use a reduction dtype that cannot carry FP32 main gradients.
                """
                bf16 = torch.bfloat16
                mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=bf16)
                fully_shard(model, mesh=mesh, mp_policy=mp)

            cfg.hf_import_path = cfg.model
            cfg.prepare = bf16_reduction
            with pytest.raises(
                ValueError, match="First-write wgrad requires FP32 gradient reduction"
            ):
                training_module.setup_model(cfg)

            def split_tied_weights(model):
                """
                Try to put the tied embedding in its own FSDP group.
                """
                bf16, fp32 = torch.bfloat16, torch.float32
                mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)
                fully_shard(model.embed_tokens, mesh=mesh, mp_policy=mp)
                fully_shard(model, mesh=mesh, mp_policy=mp)

            cfg.prepare = split_tied_weights
            with pytest.raises(
                ValueError, match="training.prepare must put tied .* in one FSDP group"
            ):
                training_module.setup_model(cfg)

    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2])
def test_dense_sharding_contract(tmp_path, world_size):
    """
    Run the dense FSDP contract checks with the requested number of CPU ranks.
    """
    rendezvous = (tmp_path / "rendezvous").as_uri()
    torch.multiprocessing.spawn(check_gradients, args=(world_size, rendezvous), nprocs=world_size)
