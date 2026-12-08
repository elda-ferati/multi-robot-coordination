"""V3 candidate: congestion-aware Hungarian allocation with V4 urgent preemption.

Isolated from the stable implementation. Avoids changing src/ or gui.py.
"""
from __future__ import annotations

from math import inf
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from cooperative_simulation_congestion_experimental import CooperativeSimulation as StableCooperative
from hungarian_allocation import hungarian
from hungarian_v4 import allocate_tasks_hungarian_v4
from pathfinding import astar


def traffic_aware_allocate(robots, tasks, environment, congestion_weight=1.0):
    """Assign pending tasks with traffic-aware Hungarian matching.

    Same strict priority tiers as V3. Congestion penalty is added only for
    pickup approach; Hungarian V4 still handles urgency preemption afterward.
    """
    available = [r for r in robots if r.current_task is None and r.goal is None]
    pending = [t for t in tasks if t.status == 'pending']
    if available and pending:
        active = [r for r in robots if r.goal is not None]
        hotspots = {}
        for r in active:
            # Nearby robot traffic contributes a mild penalty. Robots with
            # targets near pickup stations compete for the same bottlenecks.
            for position, strength in ((r.position, 1.0), (r.goal, 0.65)):
                if position is None:
                    continue
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        distance = abs(dr) + abs(dc)
                        if distance <= 2:
                            cell = (position[0] + dr, position[1] + dc)
                            hotspots[cell] = hotspots.get(cell, 0.0) + strength / (1 + distance)

        # Cache the delivery route and only evaluate pickup paths for each robot.
        route_cache = {}
        for t in pending:
            route_cache[t.task_id] = astar(environment, t.pickup, t.delivery)
        for priority in sorted({t.priority for t in pending}, reverse=True):
            if not available:
                break
            group = [t for t in pending if t.priority == priority and t.status == 'pending']
            if not group:
                continue
            costs = []
            for r in available:
                row = []
                for t in group:
                    delivery = route_cache[t.task_id]
                    pickup = astar(environment, r.position, t.pickup)
                    if pickup is None or delivery is None:
                        row.append(inf)
                        continue
                    congestion = sum(hotspots.get(cell, 0) for cell in pickup[1:])
                    # Slight pickup competition penalty to avoid two robots
                    # unnecessarily converging on the same loading zone.
                    congestion += 1.5 * hotspots.get(t.pickup, 0)
                    row.append((len(pickup) + len(delivery) - 2)
                               + congestion_weight * congestion)
                costs.append(row)
            feasible = [c for row in costs for c in row if c != inf]
            if not feasible:
                continue
            n = len(available)
            dummy = n * max(feasible) + 1
            impossible = (n + 1) * dummy
            matrix = [[impossible if c == inf else c for c in row]
                      + [dummy] * n for row in costs]
            assigned = set()
            for i, j in hungarian(matrix):
                if j >= len(group) or costs[i][j] == inf:
                    continue
                robot = available[i]
                if robot.assign_task(group[j], environment):
                    assigned.add(robot.robot_id)
            available = [r for r in available if r.robot_id not in assigned]

    # The original V4 still handles urgent preemption for busy robots.
    allocate_tasks_hungarian_v4(robots, tasks, environment)


class TrafficAwareCooperativeV3(StableCooperative):
    def __init__(self, rows=10, cols=10, horizon=12, congestion_weight=1.0):
        if congestion_weight < 0:
            raise ValueError('congestion_weight must be >= 0')
        self.congestion_weight = float(congestion_weight)
        super().__init__(rows, cols, horizon=horizon, allocator=self._assign)

    def _assign(self, robots, tasks, environment):
        traffic_aware_allocate(robots, tasks, environment, self.congestion_weight)
