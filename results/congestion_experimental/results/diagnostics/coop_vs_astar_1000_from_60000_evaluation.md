# Cooperative A* — Final Paired Evaluation

Source: `coop_vs_astar_1000_from_60000.csv`. Scenarios: **1000**; distinct seeds: **1000**.

## Reliability

- Original A* success: **1000/1000 (100.00%)**
- Experimental Cooperative A* success: **1000/1000 (100.00%)**
- Both successful: **1000/1000**
- Cooperative failures: **0**; seeds: none

## Paired outcome differences (Cooperative minus Original)

Negative differences are better for elapsed simulation steps, distance, and completion latency.
Means are conditional on **both** algorithms completing the scenario.
95% intervals use a reproducible 3,000-resample paired nonparametric bootstrap.

| Metric | Mean difference | 95% bootstrap CI |
|---|---:|---:|
| delta_steps (n=1000) | -5.006 | [-5.733, -4.258] |
| delta_distance (n=1000) | -1.226 | [-2.929, +0.421] |
| delta_normal (n=1000) | -2.891 | [-3.171, -2.615] |
| delta_urgent (n=1000) | -1.128 | [-1.255, -1.003] |

- Faster / tied / slower on successful pairs: **645 / 42 / 313**.
- Faster share among comparable successes: **64.50%**.

## Wall-clock computational cost

- Average Original runtime: **0.1194 s/scenario**.
- Average Cooperative runtime: **1.1937 s/scenario**.
- Runtime ratio (Cooperative / Original, ratio of means): **10.00×**.

## Experimental limitations and acceptance

- Matching realized moving-obstacle trajectories: **0/1000**.
- Task schedule and initial conditions are paired by seed, but obstacle paths can diverge with robot occupancy.
- The success rate applies to tested seeds, not every possible environment.
- Do not infer collision-free operation from this CSV alone: it contains no collision-count field.
- Safety smoke tests, GUI verification, and repeatability checks are separate requirements.
- Runtime includes Python execution on the test machine; it is not robot deployment latency.

## Final-demo checklist

- [ ] Run `python src/test_cooperative_astar.py` (four safety smoke tests).
- [ ] Run reproducible paired benchmark with a new nonoverlapping seed range.
- [ ] Preserve the baseline and original experiment files; no changes to `main` before final verification.
- [ ] Demonstrate five robots, dynamically arriving tasks, urgency, moving obstacles, and completed deliveries.
- [ ] Be able to explain Hungarian V4, space-time A*, reservations, anti-deadlock mechanism, and tradeoffs.
- [ ] Test the GUI manually; experimental optimizer is NOT necessarily integrated into the GUI.
