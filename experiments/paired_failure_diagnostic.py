"""Reproduce a Cooperative A* case from cooperative_vs_astar_benchmark.py.

Place this file alongside that benchmark and run:
    python experiments/paired_failure_diagnostic.py --seed 60299
    python experiments/paired_failure_diagnostic.py --seed 60824

No source files, algorithms, or CSV reports are changed.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter, deque

from cooperative_vs_astar_benchmark import (
    TOTAL_TASKS, create_scenario, create_schedule, make_case,
)


def run(seed: int, max_steps: int, window: int) -> None:
    base, _ = create_scenario(seed, 20, 20, 5)
    schedule, endpoints = create_schedule(seed, base.environment)
    sim = make_case(seed, cooperative=True)
    env = sim.environment
    native_move = env.move_dynamic_obstacles
    obstacle_rng = random.Random(seed + 7654321)

    def controlled_move(blocked_positions=None):
        saved = random.getstate()
        random.setstate(obstacle_rng.getstate())
        try:
            blocked = set(blocked_positions or ()) | endpoints
            return native_move(blocked_positions=blocked)
        finally:
            obstacle_rng.setstate(random.getstate())
            random.setstate(saved)

    env.move_dynamic_obstacles = controlled_move
    recent = deque(maxlen=window)
    next_idx = 0
    done_before = 0
    last_completion_step = 0
    for _ in range(max_steps):
        sim.step()
        while next_idx < TOTAL_TASKS and schedule[next_idx][0] == sim.time_step:
            _, task_id, pickup, delivery, priority = schedule[next_idx]
            if not sim.add_task(task_id, pickup, delivery, priority):
                raise RuntimeError(f'Could not add task id={task_id}')
            next_idx += 1
        done = sum(t.status == 'completed' for t in sim.tasks)
        if done > done_before:
            last_completion_step = sim.time_step
            done_before = done
        recent.append((sim.time_step, done,
                       tuple(r.position for r in sim.robots),
                       tuple(r.goal for r in sim.robots)))
        if (next_idx == TOTAL_TASKS and len(sim.tasks) == TOTAL_TASKS
                and all(t.status == 'completed' for t in sim.tasks)):
            break

    print(f'\n=== EXACT PAIRED BENCHMARK CASE seed={seed} ===')
    print(f'steps={sim.time_step} completed={done_before}/{TOTAL_TASKS} '
          f'last_completion_step={last_completion_step} '
          f'steps_since_progress={sim.time_step-last_completion_step} '
          f'distance={sim.total_distance} collisions={sim.collision_count}')
    print('task_status_counts:', dict(Counter(t.status for t in sim.tasks)))
    for t in sim.tasks:
        if t.status != 'completed':
            print(f'UNFINISHED TASK id={t.task_id} status={t.status} '
                  f'priority={t.priority} pickup={t.pickup} delivery={t.delivery} '
                  f'assigned_robot={t.assigned_robot}')
    for r in sim.robots:
        t = r.current_task
        print(f'ROBOT id={r.robot_id} position={r.position} goal={r.goal} '
              f'carrying={r.carrying_package} task_id={getattr(t,"task_id",None)} '
              f'task_status={getattr(t,"status",None)} '
              f'waiting={sim.robot_waiting.get(r.robot_id,"?")} '
              f'distance={sim.robot_distance.get(r.robot_id,"?")}')
    print('last dynamic obstacles:', sorted(env.dynamic_obstacles))
    print(f'LAST {len(recent)} SNAPSHOTS (step, completed, robot_positions, robot_goals):')
    for entry in recent:
        print(entry)
    if len(recent) >= 2:
        changes = sum(a[2] != b[2] for a, b in zip(recent, list(recent)[1:]))
        print(f'position_changes_within_recent_window={changes}/{len(recent)-1}')
    print('DIAGNOSIS ONLY: these observations do not by themselves establish a root cause.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--max-steps', type=int, default=450)
    parser.add_argument('--window', type=int, default=25)
    args = parser.parse_args()
    if args.max_steps < 1 or args.window < 2:
        parser.error('--max-steps must be >= 1 and --window >= 2')
    run(args.seed, args.max_steps, args.window)


if __name__ == '__main__':
    main()
