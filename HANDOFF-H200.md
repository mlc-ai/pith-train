# Qwen3.5 dense H200 sweep handoff

Snapshot at 10:16 PST on 2026-12-06. The local auto-submitter is stopped. Slurm jobs are untouched. The measured tree is `d34d100` on `deltamatch-dense-h200`, based on GB200 `ef34d40`. The only training-tree change is the SM90 FP8 extension cache path. All runs use one full 8× H200 node, sequence length 4096, global batch 64, the default allocator, synthetic data with seed 1234, and released FA4 `4.0.0b28` for BF16.

## Current results

Only 0.8B has a complete four-arm result. Other throughput and memory values below are provisional tuning measurements from steps 7–8. Final throughput is the median of each arm’s steps 7–12, averaged across its two arms. Peak is maximum allocated GiB across all logged steps. MFU uses the 0.99 PF/s H200 BF16 peak and Megatron-style model FLOPs. Loss gap is the maximum same-step BF16/FP8 difference across all cross-precision arm pairs.

| Model | BF16 tok/s/GPU · MFU | FP8+DM tok/s/GPU | Speedup | Peak GiB BF16 / FP8 | Commit | Node | Job and status |
|---|---:|---:|---:|---:|---|---|---|
| 0.8B | 75,258 · 37.5% | 83,841 | 1.114× | 77.90 / 73.61 | `d34d100` | `pool1-00810` | `1688625` four arms passed, max loss gap 0.0040 |
| 2B | 41,350 · 48.9% | 51,651 | 1.249× | 59.21 / 55.79 | `d34d100` | `pool1-00990` final | `1688361` tune, `1688662` final running |
| 4B | 18,696 · 49.7% | 24,145 | 1.292× | 112.12 / 104.89 | `ef34d40` BF16, `d34d100` FP8 and final | `pool1-00721` final | `1688291`, `1688362` tune, `1688762` final running |
| 9B | 10,889 · 53.6% | 13,781 | 1.266× | 111.48 / 108.09 | `ef34d40` BF16, `d34d100` FP8 | `pool1-00498` FP8 tune | `1688293`, `1688363` tune, final unsubmitted |
| 27B | 2,615 · 41.5% | 3,410 | 1.304× | 101.46 / 99.32 | `d34d100` | `pool1-00275` BF16 and `pool1-00937` FP8 tune | `1688295`, `1688364`, `1688527`, `1688666` tune, final unsubmitted |

The 0.8B BF16 arm medians were 74,964 and 75,552 tok/s/GPU. The FP8+DM arm medians were 81,259 and 86,424. All eight ranks reported zero timed JIT in each arm. GB200 reference speedups supplied by the user were 1.118× for 0.8B and 1.238× for 2B.

## Recipes

The four positional values below are microbatch, FSDP decoder group size, reshard flag and replay layer count. FP8 automatically enables Delta-Matching and the existing 0.8B graph recipe when eligible. Use `benchmarks.end2end.qwen35_dense_gb200` as the common entry point. 9B and 27B settings are leaders among completed candidates and can change when the remaining runs finish.

| Model | BF16 arguments | FP8+DM arguments |
|---|---|---|
| 0.8B | `8 8 0 0` | `8 8 0 0` |
| 2B | `4 12 0 0` | `4 12 0 0` |
| 4B | `4 16 0 0` | `4 16 0 0` |
| 9B | `2 4 0 0` | `4 8 1 0 --head-chunk-size 2048` |
| 27B | `4 2 1 0 --recompute 56 --head-chunk-size 2048` | `1 2 1 48 --head-chunk-size 2048` |

The WIP commit preserves the actual tuning matrices, three submitted final matrices, launcher, JIT checks and parser under `workspace/h200`. Raw logs remain local under `workspace/h200/logs` in this worktree. Earlier tuning job headers sometimes show `ef34d40` because they began before the cache patch. Their later successful FP8 candidates loaded the patched module. All four-arm jobs start at `d34d100`.

## Active jobs at handoff

| Job | Node | Work |
|---|---|---|
| `1688662` | `pool1-00990` | 2B four arms |
| `1688762` | `pool1-00721` | 4B four arms |
| `1688363` | `pool1-00498` | 9B remaining tuning |
| `1688364` | `pool1-00937` | 27B microbatch 2 tuning |
| `1688527` | `pool1-00275` | 27B microbatch 4 and 8 block-recompute tuning |
| `1688666` | `pool1-00828` | 27B microbatch 2, replay 60, head chunk 1024 |

`1688625` had finished all four 0.8B arms and was still exiting at the snapshot. No queued or active auto-submitter remains. Every job was submitted with at most one hour.

## Known issues

- Slurm warned that both account and project are close to the stale-data submission threshold. The SM90 extension initially hit `Errno 122` writing generated sources under `~/.cache/pithtrain`. Commit `d34d100` makes it honor `XDG_CACHE_HOME`, with the same default path. The launch script keeps caches and TMPDIR in a unique `/dev/shm` directory and removes it on normal job exit. Leave shared quota cleanup to the owner.
- The first tuning launcher passed the recipe file as stdin to `srun`. Those jobs ran only their first BF16 candidate. The continuation jobs use `--input=none` and rerun the remaining matrix.
- 4B microbatch 8 without recompute and 27B microbatch 2 with replay 52 and a 4096-token head chunk OOMed. Dense D256 GQA ratios are 4:1 and 6:1. The external fold at `2702edd` targets 8:1 and 16:1. These runs use the existing PithTrain SM90 Delta-Matching implementation.

## Continue and curate for PR #165

1. Poll the active jobs with `sacct -X -j 1688662,1688762,1688363,1688364,1688527,1688666`. For completed final jobs use `python3 -B workspace/h200/report.py 2b --job 1688662` and the corresponding 4B command. The parser checks all four arms and each rank's timed JIT marker.
2. Once each tuning split finishes, run `python3 -B workspace/h200/report.py 9b --pick` and the analogous 27B command. Submit each resulting matrix with `workspace/h200/run.sh MODEL final workspace/h200/MODEL-final.tsv` using `sbatch -A nvr_elm_llm -p batch -q short -C nvidia_h200 -N1 --gpus=8 --ntasks=1 --cpus-per-task=64 --time=01:00:00`, a `deltamatch-` job name, and output `workspace/h200/logs/%j-MODEL-final.log`. Append the IDs to `workspace/h200/final-jobs.tsv`. Use the same parser after completion.
3. Package the five validated settings as an H200 benchmark recipe that reuses the shared GB200 entry point. Fold the recipe commit and the minimal SM90 cache-path fix into the GB200 agent’s PR #165 branch as appropriate. The WIP matrix, Slurm helpers, logs and handoff are sweep records. No H200 recipe integration commit has been made yet.
