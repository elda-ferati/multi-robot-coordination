"""Bounded three-way benchmark for the corridor and rotation revision."""

import argparse
import csv
import json
from pathlib import Path

import benchmark_event_triggered as standard
from recovery_event_triggered import RecoveringEventTriggered
from robust_event_triggered import RobustEventTriggered
from stress_event_triggered import CONFIGS, fixture, run, warehouse
from pathfinding import astar


VARIANTS = (
    ("baseline", standard.CooperativeSimulation),
    ("recovery", RecoveringEventTriggered),
    ("robust", RobustEventTriggered),
)


def scenarios():
    for seed in (94400, 94401, 94402, 95500, 95501, 94000, 94001, 94002):
        name = "idle_blockers" if 94400 <= seed <= 94402 or seed == 95500 else "narrow_aisle"
        yield "historical", name, seed
    yield "fixture", "saturated_cycle", 0
    for index, name in enumerate(CONFIGS):
        for seed in range(96000 + 10 * index, 96002 + 10 * index):
            yield "fresh_stress", name, seed
    for seed in range(96100, 96108):
        yield "standard", "warehouse", seed


def terminal_state(sim):
    occupied = {r.position: r.robot_id for r in sim.robots}
    histories = [state["positions"] for state in sim.history[-16:]]
    return {
        "robots": [
            {
                "id": r.robot_id, "position": r.position, "goal": r.goal,
                "task": getattr(r.current_task, "task_id", None),
                "priority": getattr(r.current_task, "priority", None),
                "carrying": r.carrying_package,
                "shortest_distance": len(path) - 1 if path else None,
                "first_blocker": occupied.get(path[1]) if path and len(path) > 1 else None,
                "wait_ticks": sim.robot_waiting[r.robot_id],
            }
            for r in sim.robots
            for path in [astar(sim.environment, r.position, r.goal) if r.goal is not None else None]
        ],
        "recent_positions": histories,
    }


def cases():
    for index, (split, name, seed) in enumerate(scenarios()):
        if split == "standard":
            initial, _ = standard.create_scenario(seed, 20, 20, 5)
            schedule, endpoints = standard.create_schedule(seed, initial.environment)
        else:
            scenario = fixture(name) if split == "fixture" else warehouse(name, seed)
        offset = index % len(VARIANTS)
        for label, planner in VARIANTS[offset:] + VARIANTS[:offset]:
            class Observed(planner):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    Observed.instance = self

            cap = 450 if split == "standard" else 40 if split == "fixture" else 360
            if split == "standard":
                result, obstacle_trace = standard.run_case(Observed, initial, schedule,
                                                           endpoints, seed, cap)
                row = dict(
                    success=result["success"], completed=result["completed"], ticks=result["steps"],
                    cpu=result["cpu_seconds"], distance=result["distance"],
                    urgent=result["urgent_latency"], planner_calls=result["planner_calls"],
                    collisions=result["collisions"], safety="", error=result["error"],
                    repeated_motion=None,
                )
            else:
                row = run(Observed, scenario, seed, cap, name)
            sim = Observed.instance
            if label == (VARIANTS[offset:]+VARIANTS[:offset])[0][0]:
                reference_trace = [tuple(h["dynamic_obstacles"]) for h in sim.history]
            trace = [tuple(h["dynamic_obstacles"]) for h in sim.history]
            yield {
                "split": split, "scenario": name, "seed": seed, "planner": label, "cap": cap,
                **{key: row[key] for key in (
                    "success", "completed", "ticks", "cpu", "distance", "urgent", "planner_calls",
                    "collisions", "safety", "error", "repeated_motion",
                )},
                "cycle_recoveries": getattr(sim, "livelock_recoveries", 0),
                "corridor_admissions": getattr(sim, "corridor_admissions", 0),
                "corridor_interventions": getattr(sim, "corridor_interventions", 0),
                "goal_rotations": getattr(sim, "goal_rotations", 0),
                "rebuild_reasons": json.dumps(dict(getattr(sim, "rebuild_reasons", {}))),
                "obstacle_trace_matches_first_on_common_ticks": all(
                    a == b for a, b in zip(reference_trace, trace)),
                "failure_state": json.dumps(terminal_state(sim)) if not row["success"] else "",
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        for index, row in enumerate(cases()):
            if not index:
                writer = csv.DictWriter(handle, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(*(row[k] for k in ("split", "seed", "planner", "completed", "ticks",
                                     "safety", "error")), flush=True)


if __name__ == "__main__":
    main()
