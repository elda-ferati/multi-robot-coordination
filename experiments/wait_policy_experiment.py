"""Paired diagnostic experiment: original wait policy vs immediate detour.

Run in project root on research-improvements:
    .\\.venv\\Scripts\\python.exe wait_policy_experiment.py --seeds 10
    .\\.venv\\Scripts\\python.exe wait_policy_experiment.py --seeds 100 --start-seed 43000

Does NOT modify existing project files, GUI, models or prior reports.
WARNING: Equal nominal seeds do not necessarily guarantee equal task events.
The report explicitly checks task events and dynamic obstacle traces.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import simulation
from hungarian_v4 import allocate_tasks_hungarian_v4
from scalability_benchmark import create_scenario, MAX_STEPS, TOTAL_TASKS


def run_case(seed: int, max_wait: int):
    previous_allocator = simulation.allocate_tasks
    row = {
        "seed": seed, "max_wait": max_wait, "success": False,
        "finish": None, "distance": None, "recorded_wait": None,
        "yield_events": None, "completed": 0, "total_tasks": 0,
        "normal_avg": None, "urgent_avg": None, "error": "",
    }
    task_trace = ()
    obstacle_trace = ()
    try:
        sim, generator = create_scenario(seed, 20, 20, 5)
        sim.max_wait = max_wait
        simulation.allocate_tasks = allocate_tasks_hungarian_v4
        obstacle_steps = []
        for _ in range(MAX_STEPS):
            sim.step()
            # Snapshot after obstacle movement; compare over common step prefix.
            obstacle_steps.append(tuple(sorted(sim.environment.dynamic_obstacles)))
            if sim.time_step <= 50:
                generator.update()
            if (sim.time_step >= 50 and len(sim.tasks) == TOTAL_TASKS
                    and all(t.status == "completed" for t in sim.tasks)):
                break
        task_trace = tuple(
            (event["step"], event["task_id"], tuple(event["pickup"]),
             tuple(event["delivery"]), event["priority"])
            for event in generator.events
        )
        obstacle_trace = tuple(obstacle_steps)
        row["finish"] = sim.time_step
        row["distance"] = sim.total_distance
        row["recorded_wait"] = sum(sim.robot_waiting.values())
        row["yield_events"] = sim.yield_events
        row["completed"] = sum(t.status == "completed" for t in sim.tasks)
        row["total_tasks"] = len(sim.tasks)
        row["success"] = (row["completed"] == TOTAL_TASKS
                          and row["total_tasks"] == TOTAL_TASKS
                          and sim.collision_count == 0)
        for priority, label in ((1, "normal_avg"), (3, "urgent_avg")):
            durations = [t.completed_step - t.created_step for t in sim.tasks
                         if t.status == "completed" and t.priority == priority]
            if durations:
                row[label] = statistics.mean(durations)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        simulation.allocate_tasks = previous_allocator
    return row, task_trace, obstacle_trace


def main():
    parser = argparse.ArgumentParser(description="V4 wait-policy diagnostic")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=33000)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    output = ROOT / "results" / "diagnostics" / f"wait_policy_{args.seeds}_from_{args.start_seed}.csv"
    if output.exists():
        parser.error(f"Report already exists, refusing to overwrite: {output}")
    results = []
    print("WAIT POLICY TEST: original max_wait=2 vs immediate detour max_wait=0", flush=True)
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        baseline, baseline_tasks, baseline_obstacles = run_case(seed, 2)
        immediate, immediate_tasks, immediate_obstacles = run_case(seed, 0)
        tasks_equal = baseline_tasks == immediate_tasks
        common = min(len(baseline_obstacles), len(immediate_obstacles))
        obstacles_equal = baseline_obstacles[:common] == immediate_obstacles[:common]
        row = {
            "seed": seed,
            "baseline_success": baseline["success"], "immediate_success": immediate["success"],
            "baseline_finish": baseline["finish"], "immediate_finish": immediate["finish"],
            "delta_finish": immediate["finish"] - baseline["finish"] if immediate["finish"] is not None and baseline["finish"] is not None else None,
            "baseline_distance": baseline["distance"], "immediate_distance": immediate["distance"],
            "delta_distance": immediate["distance"] - baseline["distance"] if immediate["distance"] is not None and baseline["distance"] is not None else None,
            "baseline_wait": baseline["recorded_wait"], "immediate_wait": immediate["recorded_wait"],
            "baseline_yield": baseline["yield_events"], "immediate_yield": immediate["yield_events"],
            "baseline_normal": baseline["normal_avg"], "immediate_normal": immediate["normal_avg"],
            "baseline_urgent": baseline["urgent_avg"], "immediate_urgent": immediate["urgent_avg"],
            "same_task_events": tasks_equal,
            "same_obstacles_common_steps": obstacles_equal,
            "baseline_error": baseline["error"], "immediate_error": immediate["error"],
        }
        results.append(row)
        print(f"seed={seed} original={baseline['finish']} immediate={immediate['finish']} "
              f"delta={row['delta_finish']} tasks_same={tasks_equal} "
              f"obstacles_same={obstacles_equal} errors={baseline['error'] or immediate['error']}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    valid = [r for r in results if r["baseline_success"] and r["immediate_success"]]
    comparable = [r for r in valid if r["same_task_events"] and r["same_obstacles_common_steps"]]
    print(f"\nSuccessful pairs: {len(valid)}/{len(results)}")
    print(f"Identical task events: {sum(r['same_task_events'] for r in results)}/{len(results)}")
    print(f"Identical obstacle traces (common steps): {sum(r['same_obstacles_common_steps'] for r in results)}/{len(results)}")
    print(f"Fully comparable successful pairs: {len(comparable)}/{len(results)}")
    for name, records in (("ALL successful", valid), ("MATCHED scenarios", comparable)):
        if not records:
            continue
        print(f"{name}: mean delta steps = {statistics.mean(r['delta_finish'] for r in records):+.3f}; "
              f"mean delta distance = {statistics.mean(r['delta_distance'] for r in records):+.3f}; "
              f"improved/tied/worse steps = "
              f"{sum(r['delta_finish'] < 0 for r in records)}/"
              f"{sum(r['delta_finish'] == 0 for r in records)}/"
              f"{sum(r['delta_finish'] > 0 for r in records)}")
    print("Negative delta means immediate detour performs better.")
    if len(comparable) != len(results):
        print("CAUTION: Event/obstacle mismatches limit a causal interpretation.")
    print("Saved:", output)


if __name__ == "__main__":
    main()
