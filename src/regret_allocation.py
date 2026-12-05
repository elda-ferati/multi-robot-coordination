"""Priority-aware Regret-2 task allocation for the warehouse simulation.

Place this file inside src/. No existing implementation is modified.

For each pending task, Regret-2 measures the cost gap between its two
cheapest available robots. The task with the largest gap is allocated first,
because postponing it risks losing its most suitable robot.

This is a greedy allocation heuristic, NOT a guaranteed global optimum.
"""
from math import inf

from pathfinding import astar


def allocate_tasks_regret(robots, tasks, environment):
    """Allocate pending tasks to idle robots; higher priority first.

    Matches the interface of allocate_tasks_auction and Hungarian V3/V4.
    Uses A* distances from robot -> pickup -> delivery.
    """
    available = sorted(
        (robot for robot in robots
         if robot.current_task is None and robot.goal is None),
        key=lambda robot: robot.robot_id,
    )
    pending = [task for task in tasks if task.status == "pending"]
    if not available or not pending:
        return

    # Cost estimates are cached for this allocation call only. Moving
    # obstacles can change traversability in later simulation steps.
    delivery_cost = {}
    for task in pending:
        path = astar(environment, task.pickup, task.delivery)
        delivery_cost[task.task_id] = len(path) - 1 if path is not None else inf

    cost = {}
    for robot in available:
        for task in pending:
            d = delivery_cost[task.task_id]
            if d == inf:
                cost[robot.robot_id, task.task_id] = inf
                continue
            path = astar(environment, robot.position, task.pickup)
            cost[robot.robot_id, task.task_id] = (
                len(path) - 1 + d if path is not None else inf
            )

    # Match the priority discipline used by the reference implementations.
    for priority in sorted({task.priority for task in pending}, reverse=True):
        remaining_tasks = {
            task.task_id: task for task in pending if task.priority == priority
        }
        while available and remaining_tasks:
            options = []
            for task in remaining_tasks.values():
                feasible = sorted(
                    (cost[robot.robot_id, task.task_id], robot.robot_id, robot)
                    for robot in available
                    if cost[robot.robot_id, task.task_id] != inf
                )
                if not feasible:
                    continue
                best_cost, best_id, best_robot = feasible[0]
                # Only one feasible robot: regret is zero, rather than an
                # artificial infinity which could dominate all other tasks.
                regret = feasible[1][0] - best_cost if len(feasible) >= 2 else 0
                options.append((
                    -regret, best_cost, task.task_id,
                    best_id, best_robot, task,
                ))

            if not options:
                break

            # Max regret first. Tie-break by smallest cost, then stable IDs.
            _, _, task_id, robot_id, robot, task = min(options)
            if robot.assign_task(task, environment):
                available = [r for r in available if r.robot_id != robot_id]
                del remaining_tasks[task_id]
            else:
                # A* said reachable, but the robot rejected the task.
                # Avoid an endless loop by forbidding this pair this round.
                cost[robot_id, task_id] = inf
