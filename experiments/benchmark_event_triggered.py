"""Paired benchmark for the opt-in planner. Writes a CSV only with --output."""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter, process_time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from event_triggered_cooperative import EventTriggeredCooperative
from cooperative_simulation_congestion_experimental import CooperativeSimulation
from controlled_dynamic_wait_benchmark import create_schedule
from scalability_benchmark import create_scenario, TOTAL_TASKS


def run_case(simulator, initial, schedule, endpoints, seed, max_steps):
    sim = simulator(20, 20, horizon=12)
    sim.environment = deepcopy(initial.environment)
    for robot in initial.robots:
        if not sim.add_robot(robot.robot_id, robot.position):
            raise RuntimeError("Could not recreate the initial robot positions")

    move_obstacles = sim.environment.move_dynamic_obstacles
    obstacle_rng = random.Random(seed + 7654321)

    def controlled_move(blocked_positions):
        old_state = random.getstate()
        random.setstate(obstacle_rng.getstate())
        try:
            move_obstacles(blocked_positions=set(blocked_positions) | endpoints)
        finally:
            obstacle_rng.setstate(random.getstate())
            random.setstate(old_state)

    sim.environment.move_dynamic_obstacles = controlled_move
    next_task = 0
    trace = []
    error = ""
    wall_start = perf_counter()
    cpu_start = process_time()
    try:
        for _ in range(max_steps):
            sim.step()
            trace.append(tuple(sim.environment.dynamic_obstacles))
            while next_task < len(schedule) and schedule[next_task][0] == sim.time_step:
                _, task_id, pickup, delivery, priority = schedule[next_task]
                if not sim.add_task(task_id, pickup, delivery, priority):
                    raise RuntimeError(f"Could not release task {task_id}")
                next_task += 1
            if next_task == TOTAL_TASKS and all(t.status == "completed" for t in sim.tasks):
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    cpu_seconds = process_time() - cpu_start
    wall_seconds = perf_counter() - wall_start
    completed = [t for t in sim.tasks if t.status == "completed"]
    urgent = [t.completed_step - t.created_step for t in completed if t.priority >= 3]
    metrics = {
        "success": len(completed) == TOTAL_TASKS and not error and sim.collision_count == 0,
        "completed": len(completed),
        "steps": sim.time_step,
        "distance": sim.total_distance,
        "urgent_latency": mean(urgent) if urgent else None,
        "collisions": sim.collision_count,
        "error": error,
        "cpu_seconds": cpu_seconds,
        "wall_seconds": wall_seconds,
        "planner_calls": sim.cooperative_plans,
        "planner_cpu_seconds": getattr(sim, "planner_cpu_seconds", None),
        "reused_ticks": getattr(sim, "reused_ticks", 0),
        "rebuild_reasons": json.dumps(dict(getattr(sim, "rebuild_reasons", {})), sort_keys=True),
    }
    return metrics, trace


def paired_case(seed, max_steps):
    initial, _ = create_scenario(seed, 20, 20, 5)
    schedule, endpoints = create_schedule(seed, initial.environment)
    variants = [
        ("baseline", CooperativeSimulation),
        ("candidate", EventTriggeredCooperative),
    ]
    if seed % 2:
        variants.reverse()
    runs = {
        name: run_case(simulator, initial, schedule, endpoints, seed, max_steps)
        for name, simulator in variants
    }
    baseline, baseline_trace = runs["baseline"]
    candidate, candidate_trace = runs["candidate"]
    shared_ticks = zip(baseline_trace, candidate_trace)
    return {
        "seed": seed,
        "first_variant": variants[0][0],
        "same_obstacle_trace_on_common_ticks": all(a == b for a, b in shared_ticks),
        **{f"baseline_{key}": value for key, value in baseline.items()},
        **{f"candidate_{key}": value for key, value in candidate.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    seeds = parser.add_mutually_exclusive_group(required=True)
    seeds.add_argument("--seeds", type=int, nargs="+", help="Explicit seed list")
    seeds.add_argument("--start-seed", type=int, help="First seed in a consecutive range")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.count < 1 or args.max_steps < 1:
        parser.error("count and max-steps must be positive")
    if args.output and args.output.exists():
        parser.error("output file already exists")
    seed_list = args.seeds or range(args.start_seed, args.start_seed + args.count)
    rows = []
    for seed in seed_list:
        row = paired_case(seed, args.max_steps)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    paired = [r for r in rows if r["baseline_success"] and r["candidate_success"]]
    for variant in ("baseline", "candidate"):
        runs = sum(r[f"{variant}_success"] for r in rows)
        print(f"{variant}: {runs}/{len(rows)} successes")
        for metric in ("cpu_seconds", "wall_seconds", "planner_calls", "reused_ticks"):
            values = [r[f"{variant}_{metric}"] for r in rows]
            print(f"  {metric}: mean={mean(values):.4f}, median={median(values):.4f}")
    if paired:
        print(f"Candidate minus baseline, {len(paired)} joint successes")
        for metric in ("steps", "distance", "urgent_latency"):
            key_a, key_b = f"baseline_{metric}", f"candidate_{metric}"
            differences = [r[key_b] - r[key_a] for r in paired
                           if r[key_a] is not None and r[key_b] is not None]
            if differences:
                print(f"  {metric}: mean={mean(differences):+.4f}")


if __name__ == "__main__":
    main()
