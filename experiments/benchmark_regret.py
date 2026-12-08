"""Fair paired benchmark: Regret-2 vs Auction, Hungarian V3 and V4.

Place in project root (next to scalability_benchmark.py).
Examples:
  .\\.venv\\Scripts\\python.exe benchmark_regret.py --seeds 10
  .\\.venv\\Scripts\\python.exe benchmark_regret.py --seeds 100

Uses exactly the same create_scenario and run_one functions as the existing
scalability benchmark for 20x20, five robots. This does not edit old reports,
checkpoints, GUI, or source files. All compared algorithms are rerun afresh.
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
from scalability_benchmark import run_one

ALGORITHMS = {
    "Auction": allocate_tasks_auction,
    "Hungarian V3": allocate_tasks_hungarian_v3,
    "Hungarian V4": allocate_tasks_hungarian_v4,
    "Regret-2": allocate_tasks_regret,
}
METRICS = ("finish", "distance", "p1_avg", "p3_avg", "runtime_seconds")


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(results):
    groups = defaultdict(list)
    for record in results:
        groups[record["algorithm"]].append(record)

    summary = []
    for name in ALGORITHMS:
        records = groups[name]
        good = [r for r in records if r["success"]]
        out = {
            "algorithm": name,
            "runs": len(records),
            "successful": len(good),
            "collisions_total": sum(r["collisions"] or 0 for r in records),
            "errors": sum(bool(r["error"]) for r in records),
        }
        for metric in METRICS:
            vals = [r[metric] for r in good if r[metric] is not None]
            out[f"avg_{metric}"] = round(statistics.mean(vals), 4) if vals else None
        summary.append(out)
    return summary


def paired_deltas(results):
    by_key = {(r["seed"], r["algorithm"]): r for r in results}
    seeds = sorted({r["seed"] for r in results})
    pairs = []
    for base in ("Auction", "Hungarian V3", "Hungarian V4"):
        for seed in seeds:
            new = by_key[seed, "Regret-2"]
            old = by_key[seed, base]
            if not (new["success"] and old["success"]):
                continue
            row = {"seed": seed, "baseline": base, "candidate": "Regret-2"}
            for metric in METRICS:
                a, b = new[metric], old[metric]
                row[f"delta_{metric}"] = round(a - b, 6) if a is not None and b is not None else None
            pairs.append(row)
    return pairs


def best_found(results):
    """Retrospective per-seed best across tested algorithms (not global optimal)."""
    by_seed = defaultdict(list)
    for r in results:
        if r["success"]:
            by_seed[r["seed"]].append(r)
    records = []
    for seed, rows in sorted(by_seed.items()):
        entry = {"seed": seed, "successful_algorithms": len(rows)}
        for metric in ("finish", "distance", "p1_avg", "p3_avg"):
            eligible = [r for r in rows if r[metric] is not None]
            if not eligible:
                entry[f"best_{metric}"] = None
                entry[f"winner_{metric}"] = None
                continue
            winner = min(eligible, key=lambda r: (r[metric], r["algorithm"]))
            entry[f"best_{metric}"] = winner[metric]
            entry[f"winner_{metric}"] = winner["algorithm"]
        records.append(entry)
    return records


def main():
    parser = argparse.ArgumentParser(description="Regret-2 paired baseline benchmark")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=33000)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")

    print("REGRET-2 VS CLASSICAL ALLOCATORS — PAIRED EXPERIMENT", flush=True)
    print(f"20x20 / 5 robots / 40 dynamic tasks / 5 moving obstacles / seeds={args.seeds}")
    print("Every algorithm is rerun on identical nominal seeds; no previous CSV is overwritten.\n")

    results = []
    for i in range(args.seeds):
        seed = args.start_seed + i
        for name, allocator in ALGORITHMS.items():
            record = run_one(seed, 20, 20, 5, name, allocator)
            results.append(record)
            status = "OK" if record["success"] else "FAIL"
            print(f"seed={seed} {name:13} {status:4} "
                  f"tasks={record['completed']}/{record['total_tasks']} "
                  f"steps={record['finish']} dist={record['distance']} "
                  f"err={record['error']}", flush=True)

    output = ROOT / "results" / "regret_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.seeds}_seeds_from_{args.start_seed}"
    detailed = output / f"regret_runs_{suffix}.csv"
    summary_file = output / f"regret_summary_{suffix}.csv"
    paired_file = output / f"regret_paired_deltas_{suffix}.csv"
    best_file = output / f"regret_best_found_{suffix}.csv"
    save_csv(detailed, results)
    summary = summarize(results)
    save_csv(summary_file, summary)
    save_csv(paired_file, paired_deltas(results))
    save_csv(best_file, best_found(results))

    print("\nSUMMARY (successful runs only; lower is better)")
    print(f"{'Algorithm':14} {'Success':>8} {'Steps':>9} {'Distance':>10} {'Normal':>9} {'Urgent':>9} {'Runtime':>9}")
    for r in summary:
        fmt = lambda v: f"{v:.3f}" if v is not None else "N/A"
        print(f"{r['algorithm']:14} {r['successful']:>3}/{r['runs']:<4} "
              f"{fmt(r['avg_finish']):>9} {fmt(r['avg_distance']):>10} "
              f"{fmt(r['avg_p1_avg']):>9} {fmt(r['avg_p3_avg']):>9} "
              f"{fmt(r['avg_runtime_seconds']):>9}")
    print("\nReports saved in:", output)
    print("Warning: best-found means best among tested alternatives, not global optimum.")
    print("Existing models, GUI, source files, and reports are unchanged.")


if __name__ == "__main__":
    main()
