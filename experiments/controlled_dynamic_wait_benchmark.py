"""Paired controlled DYNAMIC-obstacle wait-policy experiment.

Place beside scalability_benchmark.py and run:
    .\\.venv\\Scripts\\python.exe controlled_dynamic_wait_benchmark.py --seeds 10
    .\\.venv\\Scripts\\python.exe controlled_dynamic_wait_benchmark.py --seeds 100

Tests Hungarian V4 at max_wait = 2, 1, 0. Task arrivals, pickups,
deliveries, priority and initial environment are fixed for each seed.
Moving obstacles have their own RNG streams; their *realized trajectories*
may still differ because the robots occupy different cells. Task endpoints
are reserved from obstacle entry so planned task arrivals are feasible.

This is a controlled variant of the original dynamic simulator, not an
identical replay of its original obstacle generation process. It modifies
no project source, GUI, checkpoint or existing report.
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

POLICIES = (2, 1, 0)


def create_schedule(seed, env):
    """Schedule chosen on initial grid, independent of subsequent robot moves."""
    rng = random.Random(seed + 10000)
    free = [(r, c) for r in range(env.rows) for c in range(env.cols)
            if env.grid[r][c] == 0]
    schedule = []
    reserved = set()
    for i in range(TOTAL_TASKS):
        for _ in range(5000):
            pickup, delivery = rng.sample(free, 2)
            if astar(env, pickup, delivery) is None:
                continue
            priority = 3 if rng.random() < .45 else 1
            schedule.append((5 * (i // 4 + 1), i + 1, pickup, delivery, priority))
            reserved.update((pickup, delivery))
            break
        else:
            raise RuntimeError("Could not generate all reachable tasks")
    return tuple(schedule), reserved


def run_case(seed, wait):
    old_allocator = simulation.allocate_tasks
    result = dict(success=False, finish=None, distance=None, waiting=None,
                  yields=None, normal=None, urgent=None, completed=0,
                  tasks=0, error="", obstacle_trace=())
    try:
        sim, _unused_generator = create_scenario(seed, 20, 20, 5)
        schedule, reserved = create_schedule(seed, sim.environment)
        env = sim.environment
        native_move = env.move_dynamic_obstacles
        obstacle_rng = random.Random(seed + 7654321)

        def controlled_obstacle_move(blocked_positions=None):
            # Isolate random choices made by original environment code.
            # Reserve job endpoints so dynamic obstacles cannot make a
            # pre-generated pickup/delivery inaccessible at arrival.
            current_global_state = random.getstate()
            random.setstate(obstacle_rng.getstate())
            try:
                blocked = set(blocked_positions or ()) | reserved
                return native_move(blocked_positions=blocked)
            finally:
                obstacle_rng.setstate(random.getstate())
                random.setstate(current_global_state)

        env.move_dynamic_obstacles = controlled_obstacle_move
        sim.max_wait = wait
        simulation.allocate_tasks = allocate_tasks_hungarian_v4
        next_task = 0
        trace = []
        for _ in range(MAX_STEPS):
            sim.step()
            trace.append(tuple(sorted(env.dynamic_obstacles)))
            while next_task < len(schedule) and schedule[next_task][0] == sim.time_step:
                _, task_id, pickup, delivery, priority = schedule[next_task]
                if not sim.add_task(task_id, pickup, delivery, priority):
                    raise RuntimeError(f"Failed to add scheduled task {task_id}")
                next_task += 1
            if (next_task == TOTAL_TASKS and len(sim.tasks) == TOTAL_TASKS
                    and all(t.status == "completed" for t in sim.tasks)):
                break
        result.update(finish=sim.time_step, distance=sim.total_distance,
                      waiting=sum(sim.robot_waiting.values()), yields=sim.yield_events,
                      completed=sum(t.status == "completed" for t in sim.tasks),
                      tasks=len(sim.tasks), obstacle_trace=tuple(trace))
        result["success"] = (result["completed"] == TOTAL_TASKS
                             and sim.collision_count == 0)
        for priority, field in ((1, "normal"), (3, "urgent")):
            durations = [t.completed_step - t.created_step for t in sim.tasks
                         if t.status == "completed" and t.priority == priority]
            result[field] = statistics.mean(durations) if durations else None
        return result, schedule
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result, ()
    finally:
        simulation.allocate_tasks = old_allocator


def mean_or_none(rows, field):
    vals = [r[field] for r in rows if r[field] is not None]
    return statistics.mean(vals) if vals else None


def main():
    parser = argparse.ArgumentParser(description="Fixed-task dynamic-obstacle policy ablation")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=43000)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    output = (ROOT / "results" / "diagnostics" /
              f"dynamic_wait_{args.seeds}_from_{args.start_seed}.csv")
    if output.exists():
        parser.error(f"Refusing to overwrite existing report: {output}")
    print("CONTROLLED DYNAMIC WAIT POLICY — Hungarian V4, 20x20, 5 robots")
    print("Fixed task schedule; moving obstacles with independent seeded RNG")
    print("Policies: max_wait=2 (baseline), 1, 0; 40 tasks; 5 moving obstacles")
    print("Obstacle trajectories can differ due to robot occupancy.\n")
    rows = []
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        cases = {}
        for wait in POLICIES:
            cases[wait] = run_case(seed, wait)
        reference, schedule2 = cases[2]
        for wait in (1, 0):
            candidate, schedule = cases[wait]
            same_tasks = bool(schedule2) and schedule == schedule2
            comparable = bool(reference["success"] and candidate["success"] and same_tasks)
            # Traces of different duration can be compared over shared steps.
            trace_base = reference["obstacle_trace"]
            trace_test = candidate["obstacle_trace"]
            shared = min(len(trace_base), len(trace_test))
            trace_equal = bool(shared) and trace_base[:shared] == trace_test[:shared]
            row = dict(
                seed=seed, wait=wait, comparable=comparable, same_tasks=same_tasks,
                obstacle_trace_same_on_common_steps=trace_equal,
                baseline_success=reference["success"], candidate_success=candidate["success"],
                baseline_steps=reference["finish"], candidate_steps=candidate["finish"],
                delta_steps=(candidate["finish"] - reference["finish"] if comparable else None),
                baseline_distance=reference["distance"], candidate_distance=candidate["distance"],
                delta_distance=(candidate["distance"] - reference["distance"] if comparable else None),
                baseline_waiting=reference["waiting"], candidate_waiting=candidate["waiting"],
                baseline_yields=reference["yields"], candidate_yields=candidate["yields"],
                baseline_normal=reference["normal"], candidate_normal=candidate["normal"],
                baseline_urgent=reference["urgent"], candidate_urgent=candidate["urgent"],
                error_baseline=reference["error"], error_candidate=candidate["error"],
            )
            rows.append(row)
            print(f"seed={seed} wait={wait} base={reference['finish']} "
                  f"new={candidate['finish']} delta={row['delta_steps']} "
                  f"tasks_same={same_tasks} obstacle_trace_same={trace_equal} "
                  f"success={comparable} errors={row['error_baseline'] or row['error_candidate']}",
                  flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSUMMARY (candidate minus max_wait=2; negative means improvement)")
    for wait in (1, 0):
        relevant = [r for r in rows if r["wait"] == wait]
        valid = [r for r in relevant if r["comparable"]]
        print(f"wait={wait}: comparable={len(valid)}/{len(relevant)}, "
              f"identical_tasks={sum(r['same_tasks'] for r in relevant)}/{len(relevant)}, "
              f"identical_obstacle_traces={sum(r['obstacle_trace_same_on_common_steps'] for r in relevant)}/{len(relevant)}")
        if valid:
            print(f"  mean_delta_steps={mean_or_none(valid, 'delta_steps'):+.3f} "
                  f"mean_delta_distance={mean_or_none(valid, 'delta_distance'):+.3f}")
            print("  improved/tied/worse:",
                  sum(r["delta_steps"] < 0 for r in valid),
                  sum(r["delta_steps"] == 0 for r in valid),
                  sum(r["delta_steps"] > 0 for r in valid))
            print(f"  mean_delta_normal={statistics.mean(r['candidate_normal'] - r['baseline_normal'] for r in valid if r['baseline_normal'] is not None and r['candidate_normal'] is not None):+.3f} "
                  f"mean_delta_urgent={statistics.mean(r['candidate_urgent'] - r['baseline_urgent'] for r in valid if r['baseline_urgent'] is not None and r['candidate_urgent'] is not None):+.3f}")
    print("CAUTION: same tasks and initial conditions, but obstacle paths can differ in response to robots.")
    print("This is a dynamic paired comparison, not strict identical-obstacle replay.")
    print("Saved:", output)


if __name__ == "__main__":
    main()
