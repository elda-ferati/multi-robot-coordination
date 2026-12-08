"""Three-way, bounded validation of the cycle-recovery revision."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import benchmark_event_triggered as benchmark
from recovery_event_triggered import RecoveringEventTriggered
from stress_event_triggered import run, fixture, warehouse


VARIANTS = [
    ("baseline", benchmark.CooperativeSimulation),
    ("original", benchmark.EventTriggeredCooperative),
    ("revision", RecoveringEventTriggered),
]


def observe(simulator):
    class Observed(simulator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            Observed.instance = self

    return Observed


def run_suite():
    replay = [93000, 93020, 93099, 93151, 93247, 93337, 93440, 93499]
    targeted = ("idle_siding", "saturated_cycle", "urgent_preemption", "obstacle_invalidation")
    cases = [
        ("fresh", seed) for seed in range(95000, 95012)
    ] + [("replay", seed) for seed in replay] + [
        ("historical", seed) for seed in (60299, 60824)
    ] + [(name, 0) for name in targeted] + [
        ("idle_blockers", 94400), ("idle_blockers", 94402),
        ("idle_blockers", 95500), ("narrow_aisle", 95501),
        ("higher_count", 95502), ("dense_obstacles", 95503), ("urgent_bursts", 95504),
    ]
    for index, (group, seed) in enumerate(cases):
        if group in ("fresh", "replay", "historical"):
            initial, _ = benchmark.create_scenario(seed, 20, 20, 5)
            schedule, endpoints = benchmark.create_schedule(seed, initial.environment)
            scenario = None
        else:
            scenario = fixture(group) if seed == 0 else warehouse(group, seed)
        order = index % 3
        for name, simulator in VARIANTS[order:] + VARIANTS[:order]:
            cls = observe(simulator)
            if scenario is None:
                result, _ = benchmark.run_case(cls, initial, schedule, endpoints, seed, 450)
                result["safety"] = ""
            else:
                info = run(cls, scenario, seed, 40 if seed == 0 else 360, group)
                result = {
                    "success": info["success"], "completed": info["completed"], "steps": info["ticks"],
                    "distance": info["distance"], "urgent_latency": info["urgent"],
                    "collisions": info["collisions"], "error": info["error"], "safety": info["safety"],
                    "cpu_seconds": info["cpu"], "planner_calls": info["planner_calls"],
                }
            instance = cls.instance
            reasons = getattr(instance, "rebuild_reasons", {})
            yield {
                "group": group, "seed": seed, "variant": name,
                **{key: result[key] for key in (
                    "success", "completed", "steps", "distance", "urgent_latency", "collisions",
                    "error", "safety", "cpu_seconds", "planner_calls",
                )},
                "stall_rebuilds": reasons.get("no_progress", 0),
                "cycle_activations": getattr(instance, "livelock_recoveries", 0),
                "escape_searches": getattr(instance, "escape_searches", 0),
                "rebuild_reasons": json.dumps(dict(reasons), sort_keys=True),
                "preemptions": sum(getattr(t, "preemption_count", 0) for t in instance.tasks),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        for row in run_suite():
            if not rows:
                writer = csv.DictWriter(handle, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            print(row["group"], row["seed"], row["variant"], row["success"],
                  row["completed"], row["steps"], row["cycle_activations"],
                  row["error"] or row["safety"], flush=True)
    for group in ("fresh", "replay", "historical"):
        for variant, _ in VARIANTS:
            runs = [r for r in rows if r["group"] == group and r["variant"] == variant]
            print(group, variant, sum(r["success"] for r in runs), len(runs),
                  {k: round(mean(r[k] for r in runs), 4) for k in (
                      "cpu_seconds", "planner_calls", "steps", "distance", "urgent_latency",
                      "stall_rebuilds", "cycle_activations", "escape_searches",
                  ) if all(r[k] is not None for r in runs)})


if __name__ == "__main__":
    main()
