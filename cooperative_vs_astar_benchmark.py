"""Controlled paired evaluation: original A* + Hungarian V4 vs prioritized Cooperative A*.

Place at project root alongside controlled_dynamic_wait_benchmark.py.
Runs identical task schedule and initial grid/robots/obstacles for each seed.
Moving obstacle RNG is isolated but trajectories are robot-dependent, NOT replay-identical.
No project source files or existing reports are modified.
"""
from __future__ import annotations

import argparse
import copy
import csv
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import simulation
from cooperative_simulation import CooperativeSimulation
from hungarian_v4 import allocate_tasks_hungarian_v4
from scalability_benchmark import create_scenario, TOTAL_TASKS
from controlled_dynamic_wait_benchmark import create_schedule


def make_case(seed, cooperative):
    base, _ = create_scenario(seed, 20, 20, 5)
    if not cooperative:
        return base
    sim = CooperativeSimulation(20, 20, horizon=12,
                                allocator=allocate_tasks_hungarian_v4)
    sim.environment = copy.deepcopy(base.environment)
    for robot in base.robots:
        if not sim.add_robot(robot.robot_id, robot.position):
            raise RuntimeError('Cannot recreate initial robot configuration')
    return sim


def run_case(seed, cooperative, schedule, endpoints, max_steps):
    old_allocator = simulation.allocate_tasks
    result = dict(success=False, steps=None, distance=None, completed=0,
                  collisions=None, normal=None, urgent=None, elapsed=None,
                  error='', obstacle_trace=(), waiting=None, cooperative_plans=None)
    try:
        sim = make_case(seed, cooperative)
        # Same independent RNG stream for exogenous obstacle proposals.
        # Realized obstacle movements can differ when robots occupy different cells.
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
        if not cooperative:
            simulation.allocate_tasks = allocate_tasks_hungarian_v4
        next_idx = 0
        obstacle_trace = []
        start = time.perf_counter()
        for _ in range(max_steps):
            sim.step()
            obstacle_trace.append(tuple(sorted(sim.environment.dynamic_obstacles)))
            while next_idx < TOTAL_TASKS and schedule[next_idx][0] == sim.time_step:
                _, task_id, pickup, delivery, priority = schedule[next_idx]
                if not sim.add_task(task_id, pickup, delivery, priority):
                    raise RuntimeError(f'Could not add task id={task_id}')
                next_idx += 1
            if (next_idx == TOTAL_TASKS and len(sim.tasks) == TOTAL_TASKS
                    and all(t.status == 'completed' for t in sim.tasks)):
                break
        result['elapsed'] = time.perf_counter() - start
        result['steps'] = sim.time_step
        result['distance'] = sim.total_distance
        result['collisions'] = sim.collision_count
        result['completed'] = sum(t.status == 'completed' for t in sim.tasks)
        result['success'] = (result['completed'] == TOTAL_TASKS
                             and len(sim.tasks) == TOTAL_TASKS
                             and sim.collision_count == 0)
        result['obstacle_trace'] = tuple(obstacle_trace)
        result['waiting'] = sum(sim.robot_waiting.values())
        result['cooperative_plans'] = getattr(sim, 'cooperative_plans', None)
        for priority, field in ((1, 'normal'), (3, 'urgent')):
            durations = [t.completed_step - t.created_step for t in sim.tasks
                         if t.status == 'completed' and t.priority == priority]
            result[field] = statistics.mean(durations) if durations else None
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        simulation.allocate_tasks = old_allocator
    return result


def mean(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return statistics.mean(vals) if vals else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=53000)
    parser.add_argument('--max-steps', type=int, default=450)
    args = parser.parse_args()
    if args.seeds < 1 or args.max_steps < 51:
        parser.error('Use --seeds >= 1 and --max-steps >= 51')
    destination = (ROOT / 'results' / 'diagnostics' /
                   f'coop_vs_astar_{args.seeds}_from_{args.start_seed}.csv')
    if destination.exists():
        parser.error(f'Report already exists; refusing to overwrite: {destination}')
    print('PAIRED: Original A* + Hungarian V4 vs Cooperative A* + Hungarian V4')
    print('20x20, 5 robots, 40 identical tasks; 5 moving obstacles, isolated RNG')
    print('Obstacle trajectories may differ due to robot occupancy.\n', flush=True)
    rows = []
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        try:
            init, _ = create_scenario(seed, 20, 20, 5)
            schedule, endpoints = create_schedule(seed, init.environment)
            baseline = run_case(seed, False, schedule, endpoints, args.max_steps)
            candidate = run_case(seed, True, schedule, endpoints, args.max_steps)
            common = min(len(baseline['obstacle_trace']), len(candidate['obstacle_trace']))
            equal_obstacles = (common > 0 and baseline['obstacle_trace'][:common]
                               == candidate['obstacle_trace'][:common])
            both_success = baseline['success'] and candidate['success']
            row = dict(seed=seed, same_tasks=True, initial_conditions_same=True,
                       obstacle_trace_same=equal_obstacles,
                       original_success=baseline['success'], cooperative_success=candidate['success'],
                       original_completed=baseline['completed'], cooperative_completed=candidate['completed'],
                       original_steps=baseline['steps'], cooperative_steps=candidate['steps'],
                       delta_steps=candidate['steps']-baseline['steps'] if both_success else None,
                       original_distance=baseline['distance'], cooperative_distance=candidate['distance'],
                       delta_distance=candidate['distance']-baseline['distance'] if both_success else None,
                       original_normal=baseline['normal'], cooperative_normal=candidate['normal'],
                       delta_normal=(candidate['normal']-baseline['normal'] if both_success and
                                     baseline['normal'] is not None and candidate['normal'] is not None else None),
                       original_urgent=baseline['urgent'], cooperative_urgent=candidate['urgent'],
                       delta_urgent=(candidate['urgent']-baseline['urgent'] if both_success and
                                     baseline['urgent'] is not None and candidate['urgent'] is not None else None),
                       original_waiting=baseline['waiting'], cooperative_waiting=candidate['waiting'],
                       coop_plans=candidate['cooperative_plans'],
                       original_runtime=baseline['elapsed'], cooperative_runtime=candidate['elapsed'],
                       original_error=baseline['error'], cooperative_error=candidate['error'])
            rows.append(row)
            print(f"seed={seed} original={baseline['steps']} coop={candidate['steps']} "
                  f"delta={row['delta_steps']} original_ok={baseline['success']} "
                  f"coop_ok={candidate['success']} trace_same={equal_obstacles} "
                  f"error={baseline['error'] or candidate['error']}", flush=True)
        except Exception as exc:
            print(f'seed={seed} SETUP_ERROR={type(exc).__name__}: {exc}', flush=True)
            raise
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    good = [r for r in rows if r['original_success'] and r['cooperative_success']]
    print('\nSUMMARY')
    print('Original success:', sum(r['original_success'] for r in rows), '/', len(rows))
    print('Cooperative success:', sum(r['cooperative_success'] for r in rows), '/', len(rows))
    print('Paired successful:', len(good), '/', len(rows))
    print('Matching obstacle traces:', sum(r['obstacle_trace_same'] for r in rows), '/', len(rows))
    if good:
        for key in ('delta_steps', 'delta_distance', 'delta_normal', 'delta_urgent'):
            print(f'Mean {key}: {mean(good, key):+.3f}')
        print('Improved/tied/worse steps:', sum(r['delta_steps'] < 0 for r in good),
              sum(r['delta_steps'] == 0 for r in good), sum(r['delta_steps'] > 0 for r in good))
    print('IMPORTANT: Means use only pairs where BOTH succeeded; also report success rates.')
    print('Obstacle trajectories respond to robot occupancy; not identical replay.')
    print('Saved:', destination)

if __name__ == '__main__':
    main()
