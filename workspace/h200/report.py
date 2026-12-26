"""Choose the fastest successful candidates and summarize the paired H200 runs."""

import argparse
import json
import math
import re
import subprocess
import time
from itertools import product
from pathlib import Path
from statistics import median
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
STEP = re.compile(
    r"\bstep (\d+)/\d+.*?cross-entropy-loss ([^ ]+).*?"
    r"tokens-per-second ([\d,]+).*?peak-gpu-memory ([\d.]+)"
)
FINAL_ORDER = ("bf16-a", "fp8-a", "fp8-b", "bf16-b")


class Step(NamedTuple):
    loss: float
    throughput: float
    allocated: float


def read_steps(log, count):
    matches = STEP.findall(log)
    rows = {
        int(step): Step(float(loss), int(rate.replace(",", "")) / 8, float(memory))
        for step, loss, rate, memory in matches
    }
    if len(matches) != count or set(rows) != set(range(1, count + 1)):
        raise ValueError(f"expected exactly {count} steps, found {len(matches)}")
    if not all(math.isfinite(step.loss) and step.throughput > 0 for step in rows.values()):
        raise ValueError("invalid loss or throughput")
    return rows


def flops_per_token(model):
    path = Path("examples/pretrain_lm") / f"qwen3.5-{model}" / "config.json"
    config = json.loads(path.read_text())
    config = config.get("text_config", config)
    hidden = config["hidden_size"]
    attention_layers = config["layer_types"].count("full_attention")
    gdn_layers = config["num_hidden_layers"] - attention_layers
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    keys = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    value_heads = config["linear_num_value_heads"]
    values = value_heads * config["linear_value_head_dim"]
    # Forward multiply-adds per token using Megatron's causal attention and GDN estimates.
    attention_macs = hidden * (3 * q + 2 * kv) + 4096 * q
    gdn_macs = (
        hidden * (2 * keys + 3 * values + 2 * value_heads)
        + config["linear_conv_kernel_dim"] * (2 * keys + values)
        + 4 * config["linear_key_head_dim"] * values
    )
    mlp_macs = 3 * hidden * config["intermediate_size"]
    head_macs = hidden * config["vocab_size"]
    return 6 * (
        attention_layers * attention_macs
        + gdn_layers * gdn_macs
        + config["num_hidden_layers"] * mlp_macs
        + head_macs
    )


def tune(model):
    candidates = {"bf16": [], "fp8": []}
    for job in sorted(LOGS.glob(f"*-{model}-tune*.log")):
        batch = job.read_text()
        starts = re.findall(r"^START (\S+) (bf16|fp8) (.*)$", batch, re.M)
        for label, precision, args in starts:
            if f"END {label} status=0\n" not in batch:
                continue
            log_path = job.with_name(f"{job.stem}-{label}.log")
            if not log_path.exists():
                continue
            step_count = int(re.search(r"--steps (\d+)", args)[1])
            try:
                steps = read_steps(log_path.read_text(), step_count)
            except ValueError as error:
                print(f"{log_path.name} {error}")
                continue
            rate = median(row.throughput for step, row in steps.items() if step >= 7)
            memory = max(row.allocated for row in steps.values())
            recipe = re.sub(r" --steps \d+", "", args).strip()
            candidates[precision].append((rate, -memory, label, recipe))
    return candidates


def pick(model):
    extra_job = ROOT / f"{model}-extra-job.txt"
    if extra_job.exists():
        job_id = extra_job.read_text().strip()
        while True:
            state = subprocess.check_output(
                ["sacct", "-X", "-n", "-P", "-j", job_id, "-o", "State"], text=True
            ).split()
            if state and state[0] in {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL"}:
                break
            time.sleep(30)
    candidates = tune(model)
    choices = {}
    for precision, entries in candidates.items():
        if not entries:
            raise ValueError(f"no successful {model} {precision} candidates")
        for rate, memory, label, args in sorted(entries, reverse=True):
            print(f"{model} {precision} {label} {rate:,.0f} tok/s/GPU {-memory:.2f} GiB {args}")
        choices[precision] = max(entries)[-1]
    lines = [f"{arm} {arm.rsplit('-', 1)[0]} {choices[arm.rsplit('-', 1)[0]]}" for arm in FINAL_ORDER]
    (ROOT / f"{model}-final.tsv").write_text("\n".join(lines) + "\n")


def result(model, job):
    parent = LOGS / f"{job}-{model}-final.log"
    batch = parent.read_text()
    meta = re.search(r"^job=(\d+) node=(\S+) commit=(\S+)", batch, re.M)
    if not meta or meta[1] != job:
        raise ValueError(f"missing metadata for {job}")
    rates = {"bf16": [], "fp8": []}
    peaks = {"bf16": [], "fp8": []}
    curves = {"bf16": [], "fp8": []}
    for arm in FINAL_ORDER:
        if f"END {arm} status=0\n" not in batch:
            raise ValueError(f"missing successful {arm}")
        precision = arm.rsplit("-", 1)[0]
        log = parent.with_name(f"{parent.stem}-{arm}.log").read_text()
        if set(re.findall(r"timed-jit=0 rank=(\d+)", log)) != set(map(str, range(8))):
            raise ValueError(f"missing timed JIT check for {arm}")
        steps = read_steps(log, 12)
        rates[precision].append(median(steps[step].throughput for step in range(7, 13)))
        peaks[precision].append(max(row.allocated for row in steps.values()))
        curves[precision].append([steps[step].loss for step in range(1, 13)])
    bf16 = median(rates["bf16"])
    fp8 = median(rates["fp8"])
    mfu = bf16 * flops_per_token(model) / 0.99e15
    gap = max(abs(a - b) for first, second in product(curves["bf16"], curves["fp8"]) for a, b in zip(first, second))
    print(
        f"| {model.upper()} | {bf16:,.0f} · {mfu:.1%} | {fp8:,.0f} | {fp8 / bf16:.3f}× | "
        f"{max(peaks['bf16']):.2f} / {max(peaks['fp8']):.2f} | {meta[3][:7]} | {meta[2]} | {job} | "
    )
    print(f"Max loss gap {gap:.4f}. Arm medians {rates}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--pick", action="store_true")
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.job:
        result(args.model, args.job)
    elif args.pick:
        pick(args.model)
    else:
        for precision, rows in tune(args.model).items():
            print(precision, sorted(rows, reverse=True))


if __name__ == "__main__":
    main()
