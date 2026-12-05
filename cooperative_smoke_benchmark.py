"""Preliminary robustness run, NOT a fair comparison to baseline algorithms.

Place this file at project root and the two modules/tests in src/.
Run: .\\.venv\\Scripts\\python.exe cooperative_smoke_benchmark.py --seeds 10
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from cooperative_simulation import CooperativeSimulation
from dynamic_tasks import DynamicTaskGenerator


def run(seed, max_steps=450):
    random.seed(seed)
    sim = CooperativeSimulation(20, 20, horizon=12)
    for row in range(4, 16):
        sim.environment.add_obstacle(row, 7)
        sim.environment.add_obstacle(row, 12)
    for i, position in enumerate([(0, 0), (0, 19), (19, 0),
                                  (19, 19), (10, 10)], start=1):
        if not sim.add_robot(i, position):
            raise RuntimeError('Cannot add robot')
    for position in [(3, 3), (4, 18), (15, 3), (18, 14), (1, 12)]:
        if not sim.environment.add_dynamic_obstacle(*position):
            raise RuntimeError('Cannot add obstacle')
    generator = DynamicTaskGenerator(
        sim, seed=seed + 10000, interval=5, tasks_per_interval=4,
        urgent_probability=.45, max_new_tasks=40,
    )
    while sim.time_step < max_steps:
        sim.step()
        if sim.time_step <= 50:
            generator.update()
        if len(sim.tasks) == 40 and all(t.status == 'completed' for t in sim.tasks):
            break
    completed = sum(t.status == 'completed' for t in sim.tasks)
    return completed == 40, completed, sim.time_step, sim.total_distance, sim.collision_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=0)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error('--seeds must be >= 1')
    successes = 0
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        try:
            success, completed, steps, distance, collisions = run(seed)
            successes += success
            print(f'seed={seed} success={success} completed={completed}/40 '
                  f'steps={steps} distance={distance} collisions={collisions}')
        except Exception as exc:
            print(f'seed={seed} ERROR={type(exc).__name__}: {exc}')
    print(f'\nSUCCESSFUL: {successes}/{args.seeds}')
    print('NOTE: Preliminary smoke benchmark only, not baseline-matched.')


if __name__ == '__main__':
    main()
