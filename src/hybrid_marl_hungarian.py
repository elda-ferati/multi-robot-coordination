"""MARL + Hungarian allocation (inference only).

Install in src/hybrid_marl_hungarian.py. No changes to existing algorithms.

Combines team-aware MARL Q estimates and A* travel cost in a single
Hungarian assignment. Priority 3 is handled before priority 1. Only the
first eight pending tasks are considered per call, matching MARL Dynamic 20.

This is a heuristic fusion, not a learned hybrid or guaranteed optimum.
"""
from __future__ import annotations

import math

import torch
from hungarian_allocation import hungarian
from marl_features_v2 import get_team_features
from pathfinding import astar


def make_hybrid_allocator(model, alpha=0.5, max_candidates=8):
    """Return simulation-compatible (robots, tasks, environment) allocator.

    alpha=1: prioritize normalized A* distance.
    alpha=0: prioritize normalized MARL Q-score.
    For 0<alpha<1: mix both. No retraining takes place.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be between 0 and 1")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    model.eval()

    def allocate_tasks_hybrid(robots, tasks, environment):
        idle = sorted(
            (r for r in robots if r.current_task is None and r.goal is None),
            key=lambda r: r.robot_id,
        )
        pending = sorted(
            (t for t in tasks if t.status == "pending"),
            key=lambda t: (-t.priority, t.task_id),
        )[:max_candidates]
        if not idle or not pending:
            return

        # Compute a path distance only for tasks being considered this round.
        delivery_distance = {}
        for task in pending:
            path = astar(environment, task.pickup, task.delivery)
            delivery_distance[task.task_id] = (
                len(path) - 1 if path is not None else math.inf
            )

        # Strict priority groups: normal tasks cannot displace urgent ones.
        for priority in sorted({t.priority for t in pending}, reverse=True):
            if not idle:
                break
            group = [t for t in pending if t.priority == priority and t.status == "pending"]
            if not group:
                continue

            pairs = []
            distances = [[math.inf for _ in group] for _ in idle]
            for i, robot in enumerate(idle):
                for j, task in enumerate(group):
                    delivery = delivery_distance[task.task_id]
                    if not math.isfinite(delivery):
                        continue
                    pickup = astar(environment, robot.position, task.pickup)
                    if pickup is None:
                        continue
                    distances[i][j] = len(pickup) - 1 + delivery
                    pairs.append((i, j, get_team_features(robot, task, robots, tasks, environment)))

            if not pairs:
                continue
            features = torch.tensor([p[2] for p in pairs], dtype=torch.float32)
            with torch.no_grad():
                raw_scores = model(features).reshape(-1).tolist()
            if any(not math.isfinite(float(q)) for q in raw_scores):
                raise ValueError("MARL model returned a non-finite Q-score")

            valid_distances = [distances[i][j] for i, j, _ in pairs]
            # Global min-max normalization across this priority group.
            # Avoid making scale depend on arbitrary units of Q-values.
            d_min, d_max = min(valid_distances), max(valid_distances)
            q_min, q_max = min(raw_scores), max(raw_scores)
            def normalize(x, lo, hi):
                return (x - lo) / (hi - lo) if hi > lo else 0.0

            fused = [[math.inf for _ in group] for _ in idle]
            for (i, j, _), q in zip(pairs, raw_scores):
                d_component = normalize(distances[i][j], d_min, d_max)
                q_component = 1.0 - normalize(float(q), q_min, q_max)
                fused[i][j] = alpha * d_component + (1.0 - alpha) * q_component

            # A dummy task is slightly more costly than any feasible choice;
            # infeasible assignments are strictly more costly than dummy tasks.
            n = len(idle)
            dummy_cost = 2.0 * n + 1.0
            impossible_cost = dummy_cost * (n + 1)
            matrix = [
                [(impossible_cost if not math.isfinite(c) else c) for c in row]
                + [dummy_cost] * n
                for row in fused
            ]
            assigned_ids = set()
            for i, j in hungarian(matrix):
                if j >= len(group) or not math.isfinite(fused[i][j]):
                    continue
                robot, task = idle[i], group[j]
                if task.status == "pending" and robot.assign_task(task, environment):
                    assigned_ids.add(robot.robot_id)
            idle = [r for r in idle if r.robot_id not in assigned_ids]

    return allocate_tasks_hybrid
