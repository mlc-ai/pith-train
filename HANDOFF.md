# Dense Qwen3.5 handoff

This is the uncurated WIP based on PR #165's head, `44c2b86`. The completed one-node benchmarks used `ef34d40`, four GB200s on one node, pure FSDP2 (PP=CP=EP=1), sequence 4096, global batch 64, AdamW, and the default allocator. BF16 used released FA4 4.0.0b28. FP8+DM used native packed scales, Delta-Matching `d4cf731`, and the DM FA4 build. Each final row is a same-node BF16/FP8/FP8/BF16 run with medians over steps 7–12 and no logged timed recompiles or recaptures. Peak GiB is allocated/reserved. MFU references 2.5 PFLOP/s BF16 and 5.0 PFLOP/s FP8.

| Model | BF16 tok/s/GPU | BF16 MFU | FP8+DM tok/s/GPU | FP8+DM MFU | Speedup | Peak GiB BF16 → FP8 | Commit | Node | Job |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| 0.8B | 156,748 | 30.91% | 175,202 | 17.27% | 1.118× | 153.39/159.10 → 145.49/154.21 | `ef34d40` | `nvl72010-T18` | `9669775` |
| 2B | 86,158 | 40.34% | 106,632 | 24.96% | 1.238× | 123.98/128.51 → 118.63/122.99 | `ef34d40` | `nvl72061-T18` | `9669620` |
| 4B | 37,596 | 39.61% | 49,803 | 26.24% | 1.325× | 121.52/136.93 → 120.15/141.14 | `ef34d40` | `nvl72007-T18` | `9670241` |
| 9B | 21,939 | 42.76% | 31,790 | 30.98% | 1.449× | 158.30/175.34 → 173.42/180.14 | `ef34d40` | `nvl72063-T18` | `9670559` |
| 27B, A1/B1 only | 5,634 | 35.40% | 8,518 | 26.76% | Pending ABBA | 149.68/180.84 → 152.27/180.85 | `ef34d40` | `nvl72176-T16` | `9670584` |

The max loss gaps across 12 steps for 0.8B through 9B were 0.0052, 0.0047, 0.0215, and 0.0048. The older two-node reference is `workspace/dense/results-2cd6997.md`. The one-node final rows already verified are also in `workspace/dense/results-1x4.md`.

## Winning one-node recipes

| Model | BF16 | FP8+DM |
|---|---|---|
| 0.8B | Microbatch 16, groups of 8 layers, kept gathered | Same, with GDN forward CUDA graphs |
| 2B | Microbatch 8, groups of 8 layers, kept gathered | Same |
| 4B | Microbatch 4, groups of 8 layers, kept gathered | Microbatch 4, groups of 16 layers, kept gathered |
| 9B | Microbatch 4, groups of 8 layers, kept gathered, selective attention replay on first 12 layers | Microbatch 4, groups of 8 layers, kept gathered |
| 27B | Microbatch 16, groups of 4 layers, reshard after forward, forward prefetch, checkpoint all 64 blocks, 4,096-token BF16 head/CE chunks | Same |

Other recipes use an unchunked BF16 head and no replay. The 2B follow-up on the ABBA node (`9669713`) measured 85,607 BF16 and 106,503 FP8+DM tok/s/GPU for 12-layer groups, so eight-layer groups remain selected. Matched BF16 reference MFU was 30.17% for 0.8B and 39.59% for 4B. The first feasible BF16 sweep recipes measured 42.57% at 9B and 13.54% at 27B. Their old two-node recipes ran out of memory on four GPUs. The fastest BF16 sweeps reached 44.35% at 9B and 35.63% at 27B. The 27B FP8+DM sweep reached 8,540 tok/s/GPU with the selected recipe.

## Jobs at the handoff

Status checked on 2026-12-06 at 18:15 UTC. The jobs below were left on their existing schedules.

| Job | Status | Work |
|---|---|---|
| `9670584` | Running | 27B same-node ABBA on `nvl72176-T16`. A1 and B1 passed, B2 in progress, A2 follows. |
| `9670556` | Queued after successful ABBA | 27B BF16 Nsight step-7 capture on the same node with the winning recipe. |
| `9670557`, `9670558` | Queued after successful capture | CPU kernel breakdown and CUDA API versus GPU idle analysis. |
| `9671584` | Queued after successful ABBA | Two BF16 step-one loss and gradient hash runs on upstream main `e4fad19`. Candidate comparison still needs to be submitted. |

Run the following at the worktree root once 27B completes.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 workspace/dense/summarize.py 27b \
  workspace/dense/logs/9670584-27b-{a1,b1,b2,a2}.log
```

Raw logs and source snapshots are under `workspace/dense/`. The sweep matrix and job provenance are in `single-node-recipes.tsv`, `single-node-jobs.tsv`, `single-node-retries.tsv`, and `single-node-finals.tsv` there. Candidate failures, including OOM, are visible in the same job logs. The profile summary and API breakdown will appear in `workspace/dense/profiles/`.

## Known issues

- The preliminary 27B BF16 probe `9668845` measured 36.04 s for step 7, with 20.02 s median device idle and about 18.71 s idle overlapping `cudaMalloc`/`cudaFree`. Exposed FSDP was 4.99 s. It peaked at 177.40 GiB allocated and 180.90 GiB reserved. The tuned capture is queued to measure the remaining loss against the historical 45.6% H200 MFU.
- Inode quotas can be exhausted by many small compiler cache files. Keep caches and job scratch in the owned worktree. Check inode and byte quotas separately, and clean only disposable files created by your session.
- The local launchers redirect JIT caches under the working directory to avoid account-wide cache writes. H200 commit `d34d100` also adds an XDG cache override for the SM90 FP8 extension. Treat this WIP workaround as a cleanup item for the curated stack.
- The shared TIRx release rejects upstream main's typed `txl.Cast` spelling. The untracked hash-check harness supplies the equivalent `txl.cast(value, dtype)` alias to both builds. Hashes are taken after token normalization and before gradient clipping. Compare the two main runs first to establish bitwise repeatability. If the stock FA4 backward drifts, the harness supports the released FA4 deterministic backward for both comparison arms. Report the exact validation mode.

## Next steps

1. Finish the 27B row from the four logs and read the tuned profile output. Compare its GPU gaps, CUDA allocator calls, exposed FSDP, GEMMs, head/CE and recompute to the preliminary probe.
2. Curate the original 30 commits `44c2b86..ef34d40` into logical patches. Keep the measured Blackwell kernels and dense Delta-Matching integration. Keep GDN graph replay and its Inductor exposure only if the tuned 0.8B recipe reproduces its gain. Keep the Hopper wgrad epilogue only with measured evidence. Remove experimental flags, cluster paths, cache overrides, logging-only changes and unused probes. Preserve the retuned H200 recipes from the H200 work.
3. Run Ruff and the import tests on each curated commit. Compare exact 27B BF16 step-one loss and all gradient shard hashes to upstream main on the same node as the queued references. Rerun the 0.8B and 27B same-node four-arm benchmarks. Keep jobs at or below one hour.
4. This handoff is WIP. Coordinate the curated history and any later PR ref update with the user. Preserve `44c2b86` and the original PR commits. Avoid force pushes and PR comments or edits.
