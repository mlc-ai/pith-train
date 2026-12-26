#!/usr/bin/env bash
set -euo pipefail
base=workspace/h200
models=(0.8b 2b 4b 9b 27b)
declare -A tune_jobs=(
    [0.8b]=1688278,1688360 [2b]=1688289,1688361 [4b]=1688291,1688362
    [9b]=1688293,1688363 [27b]=1688295,1688364,1688527
)
declare -A submitted=()
for _ in {1..120}; do
    for model in "${models[@]}"; do
        [[ -z ${submitted[$model]:-} ]] || continue
        IFS=, read -r -a expected <<< "${tune_jobs[$model]}"
        mapfile -t states < <(sacct -X -n -P -j "${tune_jobs[$model]}" -o JobIDRaw,State)
        if ((${#states[@]} != ${#expected[@]})); then continue; fi
        if printf '%s\n' "${states[@]}" | grep -Eq '\|(PENDING|RUNNING|COMPLETING|CONFIGURING|RESIZING|REQUEUED|SUSPENDED)'; then continue; fi
        if ! python3 -B "$base/report.py" "$model" --pick > "$base/$model-selection.txt"; then
            echo "No eligible recipes for $model"
            submitted[$model]=failed
            continue
        fi
        cat "$base/$model-selection.txt"
        job_id=$(sbatch --parsable -A nvr_elm_llm -p batch -q short -C nvidia_h200 -N1 --gpus=8 \
            --ntasks=1 --cpus-per-task=64 --time=01:00:00 -J "deltamatch-dense-$model-final" \
            -o "$base/logs/%j-$model-final.log" "$base/run.sh" "$model" final "$base/$model-final.tsv")
        printf '%s %s\n' "$model" "$job_id" >> "$base/final-jobs.tsv"
        submitted[$model]=$job_id
        printf 'Submitted final %s %s\n' "$model" "$job_id"
    done
    if ((${#submitted[@]} == ${#models[@]})); then exit 0; fi
    sleep 45
done
exit 1
