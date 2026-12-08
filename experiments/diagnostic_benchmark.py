"""Non-invasive diagnostics for the existing Multi Robot Coordination project.

Place beside scalability_benchmark.py; run on the research-improvements branch.
Examples:
    .\\.venv\\Scripts\\python.exe diagnostic_benchmark.py --seeds 10
    .\\.venv\\Scripts\\python.exe diagnostic_benchmark.py --seeds 30 --start-seed 43000

Does not edit source, checkpoints, GUI or previous benchmark files.
Note: robot_waiting increments in the existing simulation only for some wait
reasons; this script labels this as *recorded* waiting, not total idle time.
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


def run_case(seed: int):
    old_allocator = simulation.allocate_tasks
    record = {"seed": seed, "success": False, "finish_step": None,
              "completed": 0, "total_tasks": 0, "distance": None,
              "recorded_waiting_steps": None, "waiting_per_robot": None,
              "idle_robot_steps": 0, "busy_robot_steps": 0,
              "pending_task_steps": 0, "assigned_task_steps": 0,
              "max_pending_tasks": 0, "astar_calls": None,
              "reported_replanning_events": None,
              "yield_events": None, "yield_moves": None,
              "normal_completion_avg": None, "urgent_completion_avg": None,
              "generated_events": 0, "error": ""}
    try:
        sim, generator = create_scenario(seed, 20, 20, 5)
        simulation.allocate_tasks = allocate_tasks_hungarian_v4
        for _ in range(MAX_STEPS):
            # All these values describe the state at the start of a time step.
            record["idle_robot_steps"] += sum(r.current_task is None for r in sim.robots)
            record["busy_robot_steps"] += sum(r.current_task is not None for r in sim.robots)
            pending = sum(t.status == "pending" for t in sim.tasks)
            assigned = sum(t.status == "assigned" for t in sim.tasks)
            record["pending_task_steps"] += pending
            record["assigned_task_steps"] += assigned
            record["max_pending_tasks"] = max(record["max_pending_tasks"], pending)
            sim.step()
            if sim.time_step <= 50:
                generator.update()
            if (sim.time_step >= 50 and len(sim.tasks) == TOTAL_TASKS
                    and all(t.status == "completed" for t in sim.tasks)):
                break
        record["finish_step"] = sim.time_step
        record["completed"] = sum(t.status == "completed" for t in sim.tasks)
        record["total_tasks"] = len(sim.tasks)
        record["success"] = (record["completed"] == TOTAL_TASKS
                             and len(sim.tasks) == TOTAL_TASKS
                             and sim.collision_count == 0)
        record["distance"] = sim.total_distance
        record["recorded_waiting_steps"] = sum(sim.robot_waiting.values())
        record["waiting_per_robot"] = ";".join(
            f"{robot_id}:{steps}" for robot_id, steps in sorted(sim.robot_waiting.items()))
        record["astar_calls"] = sim.astar_calls
        record["reported_replanning_events"] = sim.replanning_events
        record["yield_events"] = sim.yield_events
        record["yield_moves"] = sim.yield_moves
        record["generated_events"] = len(generator.events)
        for priority, field in ((1, "normal_completion_avg"), (3, "urgent_completion_avg")):
            durations = [t.completed_step - t.created_step for t in sim.tasks
                         if t.priority == priority and t.status == "completed"]
            if durations:
                record[field] = round(statistics.mean(durations), 4)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        simulation.allocate_tasks = old_allocator
    return record


def main():
    parser = argparse.ArgumentParser(description="Baseline V4 simulation diagnostic")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=33000)
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("--seeds must be positive")

    records = []
    print("HUNGARIAN V4 — BASELINE DIAGNOSTIC (no code changes)", flush=True)
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        row = run_case(seed)
        records.append(row)
        print(f"seed={seed} success={row['success']} steps={row['finish_step']} "
              f"distance={row['distance']} recorded_wait={row['recorded_waiting_steps']} "
              f"idle={row['idle_robot_steps']} pending={row['pending_task_steps']} "
              f"error={row['error']}", flush=True)

    folder = ROOT / "results" / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"v4_diagnostics_{args.seeds}_from_{args.start_seed}.csv"
    if path.exists():
        parser.error(f"Refusing to overwrite existing report: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    successful = [r for r in records if r["success"]]
    print(f"\nSuccessful: {len(successful)}/{len(records)}")
    for metric in ("finish_step", "distance", "recorded_waiting_steps", "idle_robot_steps",
                   "busy_robot_steps", "pending_task_steps", "max_pending_tasks",
                   "astar_calls", "yield_events", "normal_completion_avg", "urgent_completion_avg"):
        values = [r[metric] for r in successful if r[metric] is not None]
        if values:
            print(f"{metric}: {statistics.mean(values):.3f}")
    print("\nRecorded waiting is NOT all idle time; idle may reflect no available task.")
    print("A* and replanning counters use the current simulation implementation.")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
