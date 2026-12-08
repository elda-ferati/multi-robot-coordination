"""Bounded stress comparisons for the congestion-aware and event-triggered planners."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
from pathlib import Path
import random
from statistics import mean
from time import process_time

from benchmark_event_triggered import CooperativeSimulation, EventTriggeredCooperative
from pathfinding import astar
from scalability_benchmark import create_scenario


CONFIGS = {
    "narrow_aisle": (20, 20, 8, 0, 0.45),
    "higher_count": (30, 30, 10, 5, 0.45),
    "dense_obstacles": (20, 20, 5, 30, 0.45),
    "urgent_bursts": (20, 20, 8, 5, 0.85),
    "idle_blockers": (20, 20, 8, 0, 0.45),
}


def warehouse(name, seed):
    rows, cols, count, obstacle_count, urgency = CONFIGS[name]
    initial, _ = create_scenario(seed, rows, cols, count)
    env = initial.environment
    rng = random.Random(seed + 10000)
    positions = [r.position for r in initial.robots]
    for row, col in env.dynamic_obstacles:
        env.grid[row][col] = 0
    env.dynamic_obstacles.clear()

    if name == "narrow_aisle":
        # Two rooms and a one-cell-wide, five-cell crossing with a siding.
        for row in range(rows):
            for col in range(8, 13):
                if row != 9 and (row, col) != (8, 10):
                    env.grid[row][col] = 1
                else:
                    env.grid[row][col] = 0
        positions = [(2, 2), (4, 4), (8, 7), (10, 7),
                     (2, 16), (4, 18), (8, 13), (10, 13)]
    if name == "idle_blockers":
        # Two connected rooms and one offset siding. The extra robots stay idle
        # until more work is released, so the crossing initially needs recovery.
        for row in range(rows):
            for col in range(8, 13):
                env.grid[row][col] = int(row != 9 and (row, col) != (8, 10))
        positions = [(9, 7), (9, 10), (7, 3), (6, 3),
                     (7, 16), (6, 16), (12, 3), (12, 16)]

    free = [(r, c) for r in range(rows) for c in range(cols) if not env.grid[r][c]]
    for row, col in rng.sample([cell for cell in free if cell not in positions], obstacle_count):
        assert env.add_dynamic_obstacle(row, col)
    free = [cell for cell in free if env.grid[cell[0]][cell[1]] == 0]
    schedule = []
    if name == "idle_blockers":
        schedule.append((0, 1, (9, 7), (9, 13), 3))
    task_count = 24
    for i in range(len(schedule), task_count):
        for _ in range(1000):
            if name in ("narrow_aisle", "idle_blockers"):
                left = [cell for cell in free if cell[1] < 8]
                right = [cell for cell in free if cell[1] > 12]
                pickup, delivery = rng.choice(left), rng.choice(right)
                if i % 2:
                    pickup, delivery = delivery, pickup
            else:
                pickup, delivery = rng.sample(free, 2)
            if astar(env, pickup, delivery) is not None:
                break
        else:
            raise RuntimeError("Could not sample a connected task")
        urgent = (i % 4 != 0) if name == "urgent_bursts" else rng.random() < urgency
        release = (35 if name == "idle_blockers" else 1) + (i if name == "urgent_bursts" else 2 * (i // 4))
        schedule.append((release, i + 1, pickup, delivery, 3 if urgent else 1))
    return env, positions, schedule


def fixture(name):
    # A saturated 2x2 cycle admits simultaneous rotation but no single move.
    # The 2x3 ring has free cells and two rounds of changing goals.
    if name in ("saturated_cycle", "cycle_with_space"):
        cols = 2 if name == "saturated_cycle" else 3
        env = create_empty(2, cols)
        ring = [(0, 0), (0, 1), (0, cols - 1), (1, cols - 1), (1, 1), (1, 0)]
        ring = list(dict.fromkeys(ring))
        positions = ring[:4] if cols == 2 else ring[::2]
        schedule = [(0, i + 1, cell, ring[(ring.index(cell) + 1) % len(ring)], 1)
                    for i, cell in enumerate(positions)]
        if cols == 3:
            schedule += [(8, 4 + i, drop, pickup, 3)
                         for i, (_, _, pickup, drop, _) in enumerate(schedule)]
        return env, positions, schedule
    if name == "idle_siding":
        env = create_empty(3, 5)
        for row in (0, 2):
            for col in range(5):
                if (row, col) != (0, 2):
                    env.add_obstacle(row, col)
        return env, [(1, 0), (1, 2)], [(0, 1, (1, 0), (1, 4), 3)]
    if name == "urgent_preemption":
        return create_empty(1, 12), [(0, 0)], [
            (0, 1, (0, 7), (0, 11), 1), (1, 2, (0, 0), (0, 2), 3)]
    if name == "obstacle_invalidation":
        return create_empty(2, 9), [(0, 0)], [(0, 1, (0, 0), (0, 8), 3)]
    raise ValueError(name)


def create_empty(rows, cols):
    return CooperativeSimulation(rows, cols).environment


def run(cls, scenario, seed, cap, name):
    source, positions, schedule = scenario
    sim = cls(source.rows, source.cols)
    sim.environment = deepcopy(source)
    env = sim.environment
    for i, cell in enumerate(positions, 1):
        if not sim.add_robot(i, cell):
            raise RuntimeError(f"Invalid initial position {cell}")
    endpoints = {cell for _, _, pick, drop, _ in schedule for cell in (pick, drop)}
    rng = random.Random(seed + 7654321)
    native = env.move_dynamic_obstacles

    def move_obstacles(blocked_positions):
        if name == "obstacle_invalidation":
            if sim.time_step == 2:
                assert (0, 2) not in blocked_positions
                assert env.add_dynamic_obstacle(0, 2)
            if sim.time_step == 5:
                assert env.remove_random_dynamic_obstacle()
            return
        saved = random.getstate()
        random.setstate(rng.getstate())
        try:
            native(blocked_positions=set(blocked_positions) | endpoints)
        finally:
            rng.setstate(random.getstate())
            random.setstate(saved)

    env.move_dynamic_obstacles = move_obstacles
    releases = {}
    for tick, task_id, pick, drop, priority in schedule:
        releases.setdefault(tick, []).append((task_id, pick, drop, priority))

    def release(tick):
        for item in releases.get(tick, ()):
            if not sim.add_task(*item):
                raise RuntimeError(f"Unable to release task {item[0]}")

    error = safety = ""
    state_trace = []
    active_trace = []
    started = process_time()
    try:
        release(0)
        for _ in range(cap):
            before = [r.position for r in sim.robots]
            sim.step()
            after = [r.position for r in sim.robots]
            edges = {(a, b) for a, b in zip(before, after) if a != b}
            if len(set(after)) != len(after):
                safety = "vertex conflict"
            elif any((b, a) in edges for a, b in edges):
                safety = "edge swap"
            elif any(not sim.is_free_cell(p) for p in after):
                safety = "obstacle overlap"
            elif any(abs(a[0]-b[0]) + abs(a[1]-b[1]) > 1 for a, b in zip(before, after)):
                safety = "nonadjacent move"
            if safety:
                break
            release(sim.time_step)
            state_trace.append(tuple(after))
            active_trace.append(tuple((r.goal, r.current_task.task_id if r.current_task else None)
                                      for r in sim.robots))
            if len(sim.tasks) == len(schedule) and all(t.status == "completed" for t in sim.tasks):
                break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    cpu = process_time() - started
    completed = [t for t in sim.tasks if t.status == "completed"]
    urgent = [t.completed_step-t.created_step for t in completed if t.priority >= 3]
    repeated_motion = 0
    for lag in range(2, min(13, len(state_trace)//3+1)):
        if len(set(state_trace[-lag:])) > 1 and (
            state_trace[-lag:] == state_trace[-2*lag:-lag] == state_trace[-3*lag:-2*lag]
            and active_trace[-lag:] == active_trace[-2*lag:-lag] == active_trace[-3*lag:-2*lag]
        ):
            repeated_motion = lag
            break
    return {
        "success": len(completed) == len(schedule) and not (error or safety or sim.collision_count),
        "completed": len(completed), "tasks": len(schedule), "ticks": sim.time_step,
        "cpu": round(cpu, 6), "distance": sim.total_distance,
        "urgent": mean(urgent) if urgent else None, "planner_calls": sim.cooperative_plans,
        "collisions": sim.collision_count, "safety": safety, "error": error,
        "recovery": getattr(sim, "rebuild_reasons", {}).get("no_progress", 0),
        "obstacle_rebuilds": getattr(sim, "rebuild_reasons", {}).get("obstacle", 0),
        "preemptions": sum(getattr(t, "preemption_count", 0) for t in sim.tasks),
        "repeated_motion": repeated_motion, "terminal_positions": repr([r.position for r in sim.robots]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group", choices=(*CONFIGS, "targeted"))
    parser.add_argument("--start", type=int, default=94000)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or args.output and args.output.exists():
        parser.error("Use a positive count and a new output path")
    targeted = ("idle_siding", "cycle_with_space", "saturated_cycle",
                "obstacle_invalidation", "urgent_preemption")
    cases = [(name, 0, fixture(name), 40) for name in targeted
             if args.group in (None, "targeted")]
    for group, name in enumerate(CONFIGS):
        if args.group not in (None, name):
            continue
        for seed in range(args.start + 100*group, args.start + 100*group + args.count):
            cases.append((name, seed, warehouse(name, seed), 360))
    rows = []
    for name, seed, scenario, cap in cases:
        variants = [("baseline", CooperativeSimulation), ("candidate", EventTriggeredCooperative)]
        if seed % 2:
            variants.reverse()
        pair = {"group": name, "seed": seed, "cap": cap}
        for variant, cls in variants:
            result = run(cls, scenario, seed, cap, name)
            pair.update({f"{variant}_{key}": value for key, value in result.items()})
        rows.append(pair)
        print(name, seed, [(v, pair[v+"_completed"], pair[v+"_ticks"],
                           pair[v+"_safety"] or pair[v+"_error"], pair[v+"_repeated_motion"])
                          for v in ("baseline", "candidate")], flush=True)
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(Counter((r["baseline_success"], r["candidate_success"]) for r in rows))


if __name__ == "__main__":
    main()
