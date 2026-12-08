"""Controlled A/B diagnostic: Hungarian V4 max_wait=2 versus max_wait=0.

Fixed task arrival schedule AND stationary obstacles for each paired seed.
This is an intentionally simplified ablation, NOT a full dynamic-obstacle test.
No existing project source, GUI, checkpoint or report is modified.

Place in repository root beside scalability_benchmark.py, run:
    .\\.venv\\Scripts\\python.exe controlled_wait_benchmark.py --seeds 10
    .\\.venv\\Scripts\\python.exe controlled_wait_benchmark.py --seeds 100
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import simulation
from hungarian_v4 import allocate_tasks_hungarian_v4
from pathfinding import astar
from scalability_benchmark import create_scenario, MAX_STEPS, TOTAL_TASKS


def fixed_schedule(seed, environment):
    """Pre-create 40 reachable jobs, independent of all robot movements."""
    rng = random.Random(seed + 10000)
    free = [(r, c) for r in range(environment.rows)
            for c in range(environment.cols) if environment.grid[r][c] == 0]
    if len(free) < 2:
        raise RuntimeError("Not enough free cells for task schedule")
    schedule = []
    for index in range(TOTAL_TASKS):
        for _ in range(5000):
            pickup, delivery = rng.sample(free, 2)
            if astar(environment, pickup, delivery) is not None:
                priority = 3 if rng.random() < 0.45 else 1
                schedule.append((5 * (index // 4 + 1), index + 1,
                                 pickup, delivery, priority))
                break
        else:
            raise RuntimeError("Cannot pre-create a reachable task")
    return tuple(schedule)


def run_case(seed, wait):
    original_allocator = simulation.allocate_tasks
    result = dict(seed=seed, max_wait=wait, success=False, finish=None,
                  distance=None, waiting=None, yields=None, normal=None,
                  urgent=None, completed=0, tasks=0, error="")
    try:
        sim, unused_generator = create_scenario(seed, 20, 20, 5)
        schedule = fixed_schedule(seed, sim.environment)
        # A fixed static snapshot of all 5 initially moving obstacles.
        # This prevents differences in robot trajectories from changing the
        # environment between policies; it is NOT a dynamic-obstacle study.
        sim.environment.move_dynamic_obstacles = lambda blocked_positions=None: None
        sim.max_wait = wait
        simulation.allocate_tasks = allocate_tasks_hungarian_v4
        next_task = 0
        for _ in range(MAX_STEPS):
            sim.step()
            while next_task < len(schedule) and schedule[next_task][0] == sim.time_step:
                _, task_id, pickup, delivery, priority = schedule[next_task]
                if not sim.add_task(task_id, pickup, delivery, priority):
                    raise RuntimeError(f"Failed to add precomputed task {task_id}")
                next_task += 1
            if next_task == TOTAL_TASKS and all(t.status == "completed" for t in sim.tasks):
                break
        result.update(finish=sim.time_step, distance=sim.total_distance,
                      waiting=sum(sim.robot_waiting.values()), yields=sim.yield_events,
                      completed=sum(t.status == "completed" for t in sim.tasks),
                      tasks=len(sim.tasks))
        result["success"] = result["completed"] == TOTAL_TASKS and sim.collision_count == 0
        for priority, field in ((1, "normal"), (3, "urgent")):
            values = [t.completed_step - t.created_step for t in sim.tasks
                      if t.status == "completed" and t.priority == priority]
            if values:
                result[field] = statistics.mean(values)
        return result, schedule
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result, ()
    finally:
        simulation.allocate_tasks = original_allocator


def main():
    parser = argparse.ArgumentParser(description="Controlled static-obstacle wait-policy ablation")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=33000)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    destination = ROOT / "results" / "diagnostics" / f"controlled_wait_{args.seeds}_from_{args.start_seed}.csv"
    if destination.exists():
        parser.error(f"Report already exists, refusing to overwrite: {destination}")
    results = []
    print("CONTROLLED WAIT POLICY ABLATION — fixed tasks and stationary obstacles", flush=True)
    print("Hungarian V4, 20x20, 5 robots, 40 tasks, 5 stationary obstacles", flush=True)
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        original, old_schedule = run_case(seed, 2)
        candidate, new_schedule = run_case(seed, 0)
        schedule_equal = bool(old_schedule) and old_schedule == new_schedule
        paired_success = original["success"] and candidate["success"] and schedule_equal
        delta_steps = candidate["finish"] - original["finish"] if paired_success else None
        delta_distance = candidate["distance"] - original["distance"] if paired_success else None
        row = dict(seed=seed, comparable=paired_success, same_tasks=schedule_equal,
                   original_success=original["success"], immediate_success=candidate["success"],
                   original_steps=original["finish"], immediate_steps=candidate["finish"],
                   delta_steps=delta_steps, original_distance=original["distance"],
                   immediate_distance=candidate["distance"], delta_distance=delta_distance,
                   original_wait=original["waiting"], immediate_wait=candidate["waiting"],
                   original_yield=original["yields"], immediate_yield=candidate["yields"],
                   original_normal=original["normal"], immediate_normal=candidate["normal"],
                   original_urgent=original["urgent"], immediate_urgent=candidate["urgent"],
                   original_error=original["error"], immediate_error=candidate["error"])
        results.append(row)
        print(f"seed={seed} original={original['finish']} immediate={candidate['finish']} "
              f"delta={delta_steps} same_tasks={schedule_equal} "
              f"success={paired_success} errors={original['error'] or candidate['error']}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    valid = [row for row in results if row["comparable"]]
    print(f"\nComparable successful pairs: {len(valid)}/{len(results)}")
    if valid:
        print(f"Mean delta steps: {statistics.mean(r['delta_steps'] for r in valid):+.3f}")
        print(f"Mean delta distance: {statistics.mean(r['delta_distance'] for r in valid):+.3f}")
        print("Improved / tied / worse:",
              sum(r['delta_steps'] < 0 for r in valid), "/",
              sum(r['delta_steps'] == 0 for r in valid), "/",
              sum(r['delta_steps'] > 0 for r in valid))
    print("NOTE: Obstacles are intentionally STATIONARY; do not compare means directly to the dynamic baseline.")
    print("Saved:", destination)


if __name__ == "__main__":
    main()
