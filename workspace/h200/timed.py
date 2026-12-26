"""Run the GB200 entry point and check that steps 7–12 avoid JIT compilation."""

import os
from functools import wraps
from pathlib import Path

import torch
from cutlass import cute
from triton import knobs

from benchmarks.end2end.qwen35_dense_gb200 import main
from pithtrain.tasks import pretrain_lm


def deep_gemm_cache():
    root = Path(os.environ["DG_JIT_CACHE_DIR"])
    return {path: path.stat().st_mtime_ns for path in root.rglob("*.cubin")}


def run():
    in_window = False
    late_compiles = []
    cache_before = {}
    compile_cute = type(cute.compile).__call__
    train_step = pretrain_lm.train_step

    def record(compiler):
        if in_window:
            late_compiles.append(compiler)

    def triton_start(*, already_compiled, **_):
        if not already_compiled:
            record("Triton")

    @wraps(compile_cute)
    def cute_call(*args, **kwargs):
        record("CuTe DSL")
        return compile_cute(*args, **kwargs)

    def monitored_step(cfg, dataset, step):
        nonlocal in_window, cache_before
        if step == 6:
            cache_before = deep_gemm_cache()
            in_window = True
        train_step(cfg, dataset, step)
        if step == 11:
            in_window = False
            if cache_before != deep_gemm_cache():
                late_compiles.append("DeepGEMM")
            if late_compiles:
                raise RuntimeError(f"Timed JIT detected: {sorted(set(late_compiles))}")
            print(f"timed-jit=0 rank={os.environ['RANK']}", flush=True)

    torch._dynamo.on_compile_start(lambda _: record("TorchDynamo"))
    knobs.runtime.jit_cache_hook = triton_start
    type(cute.compile).__call__ = cute_call
    pretrain_lm.train_step = monitored_step
    main()


if __name__ == "__main__":
    run()
