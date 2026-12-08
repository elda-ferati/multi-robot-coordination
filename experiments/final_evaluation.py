"""Produce an auditable Markdown report from the paired Cooperative A* benchmark CSV.

Python standard library only. Does not modify algorithms or source CSV.
Usage:
    python experiments/final_evaluation.py results/congestion_experimental/results/diagnostics/coop_vs_astar_1000_from_60000.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics as st
from pathlib import Path

REQUIRED = ('seed','original_success','cooperative_success','original_steps',
            'cooperative_steps','original_distance','cooperative_distance',
            'original_runtime','cooperative_runtime','delta_steps','delta_distance',
            'delta_normal','delta_urgent','obstacle_trace_same')

def as_bool(value: str) -> bool:
    value = value.strip().lower()
    if value in ('true','1','yes'): return True
    if value in ('false','0','no'): return False
    raise ValueError(f'Unexpected boolean value: {value!r}')

def as_float(value: str) -> float | None:
    value = value.strip()
    if not value or value.lower() in ('none','nan'): return None
    x = float(value)
    if not math.isfinite(x): return None
    return x

def interval(values: list[float], trials: int = 3000) -> tuple[float,float] | None:
    if len(values) < 2: return None
    randomizer = random.Random(20261206)
    n = len(values)
    means = []
    for _ in range(trials):
        means.append(sum(values[randomizer.randrange(n)] for __ in range(n)) / n)
    means.sort()
    return means[int(trials*0.025)], means[min(trials-1, int(trials*0.975))]

def fnum(x: float | None, unit: str = '') -> str:
    return 'n/a' if x is None else f'{x:+.3f}{unit}'

def summary(values: list[float]) -> tuple[str,str]:
    if not values: return 'n/a', 'n/a'
    low_high = interval(values)
    ci = f'[{low_high[0]:+.3f}, {low_high[1]:+.3f}]' if low_high else 'n/a'
    return f'{st.mean(values):+.3f}', ci

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path', type=Path)
    parser.add_argument('--output', type=Path, help='Defaults to <input-stem>_evaluation.md next to CSV')
    args = parser.parse_args()
    if not args.csv_path.is_file(): parser.error(f'Missing file: {args.csv_path}')
    with args.csv_path.open(encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        missing = set(REQUIRED) - set(reader.fieldnames or ())
        if missing: parser.error(f'Missing columns: {sorted(missing)}')
        rows = list(reader)
    if not rows: parser.error('CSV is empty')
    seeds = [r['seed'] for r in rows]
    if len(set(seeds)) != len(seeds): parser.error('Duplicate seeds in CSV')
    baseline_ok = [r for r in rows if as_bool(r['original_success'])]
    candidate_ok = [r for r in rows if as_bool(r['cooperative_success'])]
    paired = [r for r in rows if as_bool(r['original_success']) and as_bool(r['cooperative_success'])]
    delta_keys = ('delta_steps','delta_distance','delta_normal','delta_urgent')
    n = len(rows)
    lines = [
        '# Cooperative A* — Final Paired Evaluation', '',
        f'Source: `{args.csv_path.name}`. Scenarios: **{n}**; distinct seeds: **{len(set(seeds))}**.',
        '', '## Reliability', '',
        f'- Original A* success: **{len(baseline_ok)}/{n} ({len(baseline_ok)/n:.2%})**',
        f'- Experimental Cooperative A* success: **{len(candidate_ok)}/{n} ({len(candidate_ok)/n:.2%})**',
        f'- Both successful: **{len(paired)}/{n}**',
        f'- Cooperative failures: **{n-len(candidate_ok)}**; seeds: '+(', '.join(r['seed'] for r in rows if not as_bool(r['cooperative_success'])) or 'none'),
        '', '## Paired outcome differences (Cooperative minus Original)', '',
        'Negative differences are better for elapsed simulation steps, distance, and completion latency.',
        'Means are conditional on **both** algorithms completing the scenario.',
        '95% intervals use a reproducible 3,000-resample paired nonparametric bootstrap.',
        '', '| Metric | Mean difference | 95% bootstrap CI |', '|---|---:|---:|',
    ]
    for key in delta_keys:
        vals = [v for r in paired if (v := as_float(r[key])) is not None]
        mean, ci = summary(vals)
        lines.append(f'| {key} (n={len(vals)}) | {mean} | {ci} |')
    steps = [as_float(r['delta_steps']) for r in paired]
    steps = [x for x in steps if x is not None]
    if steps:
        better, tied, worse = sum(x<0 for x in steps),sum(x==0 for x in steps),sum(x>0 for x in steps)
        lines += ['', f'- Faster / tied / slower on successful pairs: **{better} / {tied} / {worse}**.',
                  f'- Faster share among comparable successes: **{better/len(steps):.2%}**.']
    runtime_rows = [r for r in paired if as_float(r['original_runtime']) is not None
                    and as_float(r['cooperative_runtime']) is not None]
    lines += ['', '## Wall-clock computational cost', '']
    if runtime_rows:
        orig = [as_float(r['original_runtime']) for r in runtime_rows]
        coop = [as_float(r['cooperative_runtime']) for r in runtime_rows]
        lines += [f'- Average Original runtime: **{st.mean(orig):.4f} s/scenario**.',
                  f'- Average Cooperative runtime: **{st.mean(coop):.4f} s/scenario**.',
                  f'- Runtime ratio (Cooperative / Original, ratio of means): **{st.mean(coop)/st.mean(orig):.2f}×**.' if st.mean(orig)>0 else '- Runtime ratio: n/a.']
    else: lines += ['- No recorded runtimes.']
    traces_same = sum(as_bool(r['obstacle_trace_same']) for r in rows)
    lines += ['', '## Experimental limitations and acceptance', '',
              f'- Matching realized moving-obstacle trajectories: **{traces_same}/{n}**.',
              '- Task schedule and initial conditions are paired by seed, but obstacle paths can diverge with robot occupancy.',
              '- The success rate applies to tested seeds, not every possible environment.',
              '- Do not infer collision-free operation from this CSV alone: it contains no collision-count field.',
              '- Safety smoke tests, GUI verification, and repeatability checks are separate requirements.',
              '- Runtime includes Python execution on the test machine; it is not robot deployment latency.',
              '', '## Final-demo checklist', '',
              '- [ ] Run `python src/test_cooperative_astar.py` (four safety smoke tests).',
              '- [ ] Run reproducible paired benchmark with a new nonoverlapping seed range.',
              '- [ ] Preserve the baseline and original experiment files; no changes to `main` before final verification.',
              '- [ ] Demonstrate five robots, dynamically arriving tasks, urgency, moving obstacles, and completed deliveries.',
              '- [ ] Be able to explain Hungarian V4, space-time A*, reservations, anti-deadlock mechanism, and tradeoffs.',
              '- [ ] Test the GUI manually; experimental optimizer is NOT necessarily integrated into the GUI.',
              '']
    output = args.output or args.csv_path.with_name(args.csv_path.stem + '_evaluation.md')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[:23]))
    print(f'\nFull report saved: {output}')

if __name__ == '__main__': main()
