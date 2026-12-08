"""Diagnose Cooperative A* incomplete deliveries without changing project code.

Place beside cooperative_smoke_benchmark.py and run:
  .\\.venv\\Scripts\\python.exe experiments/cooperative_failure_diagnostic.py --seed 16
"""
import argparse
import random
import sys
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cooperative_simulation import CooperativeSimulation
from dynamic_tasks import DynamicTaskGenerator

ROBOT_STARTS = [(0, 0), (0, 19), (19, 0), (19, 19), (10, 10)]
DYNAMIC_STARTS = [(3, 3), (4, 18), (15, 3), (18, 14), (1, 12)]


def create(seed):
    random.seed(seed)
    sim = CooperativeSimulation(20, 20, horizon=12)
    for row in range(4, 16):
        sim.environment.add_obstacle(row, 7)
        sim.environment.add_obstacle(row, 12)
    for i, position in enumerate(ROBOT_STARTS, start=1):
        assert sim.add_robot(i, position), ('cannot add robot', i, position)
    for position in DYNAMIC_STARTS:
        assert sim.environment.add_dynamic_obstacle(*position), ('cannot add obstacle', position)
    generator = DynamicTaskGenerator(
        sim, seed=seed + 10000, interval=5, tasks_per_interval=4,
        urgent_probability=.45, max_new_tasks=40,
    )
    return sim, generator


def run(seed, max_steps=450, window=40):
    sim, generator = create(seed)
    recent = deque(maxlen=window)
    last_progress = 0
    last_complete_step = 0
    for _ in range(max_steps):
        sim.step()
        if sim.time_step <= 50:
            generator.update()
        n_done = sum(t.status == 'completed' for t in sim.tasks)
        if n_done > last_progress:
            last_progress = n_done
            last_complete_step = sim.time_step
        positions = tuple(r.position for r in sim.robots)
        targets = tuple(r.goal for r in sim.robots)
        recent.append((sim.time_step, n_done, positions, targets))
        if len(sim.tasks) == 40 and n_done == 40:
            break
    print(f'\n=== seed={seed} ===')
    print(f'steps={sim.time_step} completed={last_progress}/{len(sim.tasks)} '
          f'last_completion_step={last_complete_step} '
          f'steps_since_progress={sim.time_step-last_complete_step} '
          f'distance={sim.total_distance} collisions={sim.collision_count}')
    task_counts = Counter(t.status for t in sim.tasks)
    print('task_status_counts:', dict(task_counts))
    unfinished = [t for t in sim.tasks if t.status != 'completed']
    for t in unfinished:
        print(f'UNFINISHED TASK id={t.task_id} status={t.status} priority={t.priority} '
              f'pickup={t.pickup} delivery={t.delivery} assigned_robot={t.assigned_robot}')
    for r in sim.robots:
        task = r.current_task
        print(f'ROBOT id={r.robot_id} position={r.position} goal={r.goal} '
              f'carrying={r.carrying_package} task_id={getattr(task,"task_id",None)} '
              f'task_status={getattr(task,"status",None)} '
              f'waiting={sim.robot_waiting.get(r.robot_id,"?")} '
              f'distance={sim.robot_distance.get(r.robot_id,"?")}')
    print('last dynamic obstacles:', sorted(sim.environment.dynamic_obstacles))
    print(f'LAST {len(recent)} STATE SNAPSHOTS (step, completed, positions, goals):')
    for entry in recent:
        print(entry)
    if len(recent) > 1:
        p_changes = sum(a[2] != b[2] for a,b in zip(list(recent)[:-1],list(recent)[1:]))
        print(f'position_changes_within_recent_window={p_changes}/{len(recent)-1}')
    if last_progress < 40:
        print('DIAGNOSIS: incomplete at cap; inspect unfinished tasks and recent movement. '
              'No definitive root cause is asserted by this report.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=16)
    ap.add_argument('--max-steps', type=int, default=450)
    ap.add_argument('--window', type=int, default=20)
    args = ap.parse_args()
    run(args.seed, args.max_steps, args.window)


if __name__ == '__main__':
    main()
