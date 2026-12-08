"""Paired test of Hybrid MARL + Hungarian vs existing baselines.

Place in project root, beside benchmark_regret.py.
Example:
    .\\.venv\\Scripts\\python.exe benchmark_hybrid.py --seeds 10
    .\\.venv\\Scripts\\python.exe benchmark_hybrid.py --seeds 100 --start-seed 43000

No existing models or experiment outputs are overwritten. Checkpoint inference
is fixed; only the hybrid fusion coefficient varies.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auction_allocation import allocate_tasks_auction
from hungarian_v3 import allocate_tasks_hungarian_v3
from hungarian_v4 import allocate_tasks_hungarian_v4
from regret_allocation import allocate_tasks_regret
from marl_generalization_benchmark import load_model, build_allocator
from hybrid_marl_hungarian import make_hybrid_allocator
from scalability_benchmark import run_one

METRICS = ("finish", "distance", "p1_avg", "p3_avg", "runtime_seconds")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, names):
    by_name = defaultdict(list)
    for row in rows:
        by_name[row["algorithm"]].append(row)
    summary = []
    for name in names:
        records = by_name[name]
        good = [r for r in records if r["success"]]
        item = {"algorithm": name, "runs": len(records), "successful": len(good),
                "errors": sum(bool(r["error"]) for r in records),
                "total_collisions": sum((r["collisions"] or 0) for r in records)}
        for metric in METRICS:
            values = [r[metric] for r in good if r[metric] is not None]
            item[f"mean_{metric}"] = round(statistics.mean(values), 6) if values else None
        summary.append(item)
    return summary


def paired(rows, hybrid_names):
    index = {(r["seed"], r["algorithm"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    result = []
    for name in hybrid_names:
        for base in ("Auction", "Hungarian V3", "Hungarian V4", "Regret-2", "MARL Dynamic 20"):
            for seed in seeds:
                candidate, reference = index[seed, name], index[seed, base]
                if not candidate["success"] or not reference["success"]:
                    continue
                item = {"seed": seed, "candidate": name, "baseline": base}
                for metric in METRICS:
                    a, b = candidate[metric], reference[metric]
                    item[f"delta_{metric}"] = round(a - b, 6) if a is not None and b is not None else None
                result.append(item)
    return result


def best_found(rows):
    by_seed = defaultdict(list)
    for row in rows:
        if row["success"]:
            by_seed[row["seed"]].append(row)
    results = []
    for seed, records in sorted(by_seed.items()):
        item = {"seed": seed, "successful_algorithms": len(records)}
        for metric in ("finish", "distance", "p1_avg", "p3_avg"):
            candidates = [r for r in records if r[metric] is not None]
            if candidates:
                best = min(candidates, key=lambda r: (r[metric], r["algorithm"]))
                item[f"best_{metric}"] = best[metric]
                item[f"winner_{metric}"] = best["algorithm"]
            else:
                item[f"best_{metric}"] = None
                item[f"winner_{metric}"] = None
        results.append(item)
    return results


def main():
    parser = argparse.ArgumentParser(description="Hybrid MARL + Hungarian paired benchmark")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=33000)
    parser.add_argument("--alphas", default="0.25,0.50,0.75", help="comma-separated fusion weights")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    try:
        alphas = [float(s.strip()) for s in args.alphas.split(",")]
    except ValueError:
        parser.error("--alphas must be comma-separated decimal numbers")
    if not alphas or any(a < 0 or a > 1 for a in alphas) or len(set(alphas)) != len(alphas):
        parser.error("--alphas must be unique numbers between 0 and 1")

    import torch
    torch.set_num_threads(2)
    model = load_model()  # Fixed Dynamic-20 checkpoint, inference only.
    algorithms = {
        "Auction": allocate_tasks_auction,
        "Hungarian V3": allocate_tasks_hungarian_v3,
        "Hungarian V4": allocate_tasks_hungarian_v4,
        "Regret-2": allocate_tasks_regret,
        "MARL Dynamic 20": build_allocator(model),
    }
    hybrid_names = []
    for alpha in alphas:
        label = f"Hybrid a={alpha:.2f}"
        hybrid_names.append(label)
        algorithms[label] = make_hybrid_allocator(model, alpha=alpha, max_candidates=8)

    print("HYBRID MARL + HUNGARIAN — FAIR PAIRED BENCHMARK", flush=True)
    print(f"20x20, 5 robots, 40 dynamic tasks, 5 moving obstacles; seeds={args.seeds}")
    print(f"Seeds start at {args.start_seed}; hybrid alpha values: {alphas}")
    print("All baselines rerun on identical nominal seeds; no retraining.\n")

    rows = []
    for offset in range(args.seeds):
        seed = args.start_seed + offset
        for name, algorithm in algorithms.items():
            result = run_one(seed, 20, 20, 5, name, algorithm)
            rows.append(result)
            status = "OK" if result["success"] else "FAIL"
            print(f"seed={seed} {name:16} {status:4} "
                  f"tasks={result['completed']}/{result['total_tasks']} "
                  f"steps={result['finish']} dist={result['distance']} "
                  f"error={result['error']}", flush=True)

    destination = ROOT / "results" / "hybrid_benchmark"
    destination.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.seeds}_from_{args.start_seed}"
    write_csv(destination / f"hybrid_runs_{suffix}.csv", rows)
    summary = summarize(rows, algorithms.keys())
    write_csv(destination / f"hybrid_summary_{suffix}.csv", summary)
    write_csv(destination / f"hybrid_paired_{suffix}.csv", paired(rows, hybrid_names))
    write_csv(destination / f"hybrid_best_found_{suffix}.csv", best_found(rows))

    print("\nSUMMARY (lower is better; mean of successful runs)")
    print(f"{'Algorithm':17} {'Success':>8} {'Steps':>9} {'Distance':>10} {'Normal':>9} {'Urgent':>9} {'Runtime':>9}")
    for row in summary:
        def fmt(value):
            return "N/A" if value is None else f"{value:.3f}"
        print(f"{row['algorithm']:17} {row['successful']:>3}/{row['runs']:<4} "
              f"{fmt(row['mean_finish']):>9} {fmt(row['mean_distance']):>10} "
              f"{fmt(row['mean_p1_avg']):>9} {fmt(row['mean_p3_avg']):>9} "
              f"{fmt(row['mean_runtime_seconds']):>9}")
    print("Saved to:", destination)
    print("Best-found is best among tested alternatives, not global optimum.")
    print("Existing source, GUI, checkpoints and previous reports unchanged.")


if __name__ == "__main__":
    main()
