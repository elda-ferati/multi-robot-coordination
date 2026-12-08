"""Compare stable congestion-aware Cooperative A* vs traffic-aware V3.

Both use identical task schedules and initial configurations for every seed.
Dynamic obstacle traces are robot-dependent, NOT necessarily identical.
"""
from __future__ import annotations
import argparse
import csv
import importlib.util
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import cooperative_vs_astar_benchmark as bench
from cooperative_simulation_congestion_experimental import CooperativeSimulation as Stable
from traffic_aware_v3 import TrafficAwareCooperativeV3
from scalability_benchmark import create_scenario
from controlled_dynamic_wait_benchmark import create_schedule


def run_variant(seed, schedule, endpoints, klass, max_steps):
    bench.CooperativeSimulation = klass
    return bench.run_case(seed, True, schedule, endpoints, max_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--start-seed', type=int, default=71000)
    parser.add_argument('--max-steps', type=int, default=450)
    parser.add_argument('--congestion-weight', type=float, default=1.0)
    args = parser.parse_args()
    if args.seeds < 1 or args.congestion_weight < 0:
        parser.error('seeds >=1 and congestion-weight >=0 required')
    output = ROOT / 'results' / 'traffic_v3' / f'paired_{args.seeds}_from_{args.start_seed}_w{args.congestion_weight:g}.csv'
    if output.exists():
        parser.error(f'CSV exists, refusing overwrite: {output}')
    rows = []
    class Candidate(TrafficAwareCooperativeV3):
        def __init__(self, rows=10, cols=10, horizon=12, allocator=None):
            super().__init__(rows, cols, horizon, congestion_weight=args.congestion_weight)
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        initial, _ = create_scenario(seed, 20, 20, 5)
        schedule, endpoints = create_schedule(seed, initial.environment)
        stable = run_variant(seed, schedule, endpoints, Stable, args.max_steps)
        v3 = run_variant(seed, schedule, endpoints, Candidate, args.max_steps)
        success_pair = stable['success'] and v3['success']
        r = {'seed':seed, 'stable_success':stable['success'],'v3_success':v3['success'],
             'stable_completed':stable['completed'],'v3_completed':v3['completed'],
             'stable_steps':stable['steps'],'v3_steps':v3['steps'],
             'delta_steps': v3['steps']-stable['steps'] if success_pair else '',
             'delta_distance':v3['distance']-stable['distance'] if success_pair else '',
             'delta_urgent':v3['urgent']-stable['urgent'] if success_pair and stable['urgent'] is not None and v3['urgent'] is not None else '',
             'stable_runtime_s':stable['elapsed'],'v3_runtime_s':v3['elapsed'],
             'stable_collision':stable['collisions'],'v3_collision':v3['collisions'],
             'stable_error':stable['error'],'v3_error':v3['error']}
        rows.append(r)
        print(f"seed={seed} stable={stable['steps']} v3={v3['steps']} delta={r['delta_steps']} stable_ok={stable['success']} v3_ok={v3['success']} error={v3['error']}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    good = [r for r in rows if r['stable_success'] and r['v3_success']]
    def average(key, sample=good):
        vals = [r[key] for r in sample if isinstance(r[key], (int, float))]
        return statistics.mean(vals) if vals else None
    print('\nSUMMARY')
    print(f"Stable success: {sum(r['stable_success'] for r in rows)}/{len(rows)}")
    print(f"V3 success: {sum(r['v3_success'] for r in rows)}/{len(rows)}")
    print(f'Both successful: {len(good)}/{len(rows)}')
    for key in ['delta_steps','delta_distance','delta_urgent']:
        print(f'Mean {key}: {average(key)}')
    print('V3 improved/tied/worse:', sum(r['delta_steps']<0 for r in good),sum(r['delta_steps']==0 for r in good),sum(r['delta_steps']>0 for r in good))
    print('Mean stable runtime_s:', average('stable_runtime_s',rows))
    print('Mean V3 runtime_s:', average('v3_runtime_s',rows))
    print('CAUTION: obstacle trajectories are occupancy-dependent.')
    print('Saved:',output)

if __name__ == '__main__':
    main()
