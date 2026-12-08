# Experimental prioritized Cooperative A*

This is an **optional prototype** grounded in the uploaded `src/` code, not a replacement for the original simulator. It uses a space-time reservation table, wait actions, prioritized planning, and per-step replanning after dynamic obstacles move. It is **not** a globally optimal multi-agent path-finding solver. Idle/unplanned robot cells are conservatively held throughout the planning horizon, to preserve safety; this can reduce throughput.

## Install in Windows / VS Code

From this archive, copy:

- `src/cooperative_astar.py` to your existing project `src/` folder
- `src/cooperative_simulation.py` to `src/`
- `src/test_cooperative_astar.py` to `src/`
- `cooperative_smoke_benchmark.py` to project root

Do not overwrite `src/simulation.py`, `src/pathfinding.py`, `src/gui.py` or your MARL models.

From project root run:

```powershell
.\.venv\Scripts\python.exe src/test_cooperative_astar.py
.\.venv\Scripts\python.exe cooperative_smoke_benchmark.py --seeds 10
```

`CooperativeSimulation` extends the original `Simulation` but overrides `step`. It uses Hungarian V4 allocation by default. Import using `from cooperative_simulation import CooperativeSimulation` when the `src` folder is on `sys.path`.

## Scientific limits

The 10-seed smoke benchmark checks completion, basic safety and integration in a **new illustrative warehouse layout**, not the original experiment's exact map. It must not be compared directly with previous `211.94`-step means. A rigorous comparison next requires recreating the same initial maps, identical externally scheduled tasks, controlled obstacle policies, and recording runtime, completion, normal/urgent latency, distance, and failed cases for both planners.

Moving obstacles can follow different trajectories due to different robot occupancy. That is an endogenous interaction and must be reported. Planning cost can be much higher than spatial A*: per-tick replanning with horizon 12 is intentional for this prototype. The current `astar_calls` base counter does not reflect `cooperative_plans`.
