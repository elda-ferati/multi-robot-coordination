"""Opt-in experimental prioritized Cooperative A* simulation.

Use CooperativeSimulation instead of Simulation for an isolated experiment.
Do NOT replace the existing simulation.py or GUI. Assignment is kept as a
separate policy; the default is Hungarian V4, selectable at construction.
"""

from cooperative_astar import ReservationTable, space_time_astar
from hungarian_v4 import allocate_tasks_hungarian_v4
from simulation import Simulation


class CooperativeSimulation(Simulation):
    def __init__(self, rows=10, cols=10, horizon=12, allocator=None):
        super().__init__(rows, cols)
        if horizon < 1:
            raise ValueError('horizon must be >= 1')
        self.horizon = horizon
        self.allocator = allocator or allocate_tasks_hungarian_v4
        self.cooperative_plans = 0
        self.cooperative_waits = 0

    def step(self):
        self.time_step += 1
        occupied = {robot.position for robot in self.robots}
        self.environment.move_dynamic_obstacles(blocked_positions=occupied)
        self.allocator(self.robots, self.tasks, self.environment)

        for robot in self.robots:
            self.process_robot_task(robot)

        # Park idle robots away from pickup/delivery goals of active robots.
        # We MUST plan the displacement before the active robot: otherwise an
        # idle robot permanently reserves its parking cell and causes livelock.
        active_goals = {r.goal for r in self.robots if r.goal is not None}
        all_task_goals = {
            point for task in self.tasks if task.status != 'completed'
            for point in (task.pickup, task.delivery)
        }
        occupied_now = {r.position for r in self.robots}
        displaced_idle = {}
        for idle in self.robots:
            if idle.goal is not None or idle.position not in active_goals:
                continue
            # Prefer a free neighbor that is neither occupied nor a future
            # pickup/delivery station. Re-evaluate every tick.
            alternatives = [p for p in self.neighbors(idle.position)
                            if p not in occupied_now and p not in active_goals]
            alternatives.sort(key=lambda p: (p in all_task_goals, p))
            if alternatives:
                displaced_idle[idle.robot_id] = alternatives[0]

        # Detect prolonged congestion, including stationary robots that are
        # not parked on a goal but obstruct a narrow corridor.
        congested = [r for r in self.robots if r.goal is not None
                     and self.robot_waiting[r.robot_id] >= 12]
        if congested:
            # Relocate a nearby idle robot at most one cell each tick. Only
            # move it when it has a free, non-goal parking option.
            for idle in self.robots:
                if idle.goal is not None or idle.robot_id in displaced_idle:
                    continue
                if not any(abs(idle.position[0]-r.position[0])
                           + abs(idle.position[1]-r.position[1]) <= 3
                           for r in congested):
                    continue
                candidates = [p for p in self.neighbors(idle.position)
                              if p not in occupied_now and p not in active_goals
                              and p not in all_task_goals]
                candidates.sort(key=lambda p: (min(abs(p[0]-r.position[0])
                                     + abs(p[1]-r.position[1]) for r in congested),p), reverse=True)
                if candidates:
                    displaced_idle[idle.robot_id] = candidates[0]

        # A two-robot goal swap cannot be executed directly: an edge swap is
        # forbidden. Make one robot step into a free sidestep cell first.
        # This also breaks persistent pickup-to-pickup swaps.
        forced_sidestep = {}
        for i, a in enumerate(self.robots):
            if a.goal is None:
                continue
            for b in self.robots[i + 1:]:
                if (b.goal is not None and a.goal == b.position
                        and b.goal == a.position):
                    candidate = max((a, b), key=lambda r: r.robot_id)
                    alternatives = [p for p in self.neighbors(candidate.position)
                                    if p not in occupied_now and p not in active_goals]
                    alternatives.sort(key=lambda p: (p in all_task_goals, p))
                    if alternatives:
                        forced_sidestep[candidate.robot_id] = alternatives[0]

        # When multiple robots want a cell held by an active, stalled robot,
        # a contender may move aside to free an exit lane for the occupant.
        for occupant in self.robots:
            if occupant.goal is None or self.robot_waiting[occupant.robot_id] < 12:
                continue
            contenders = [r for r in self.robots if r.robot_id != occupant.robot_id
                          and r.goal == occupant.position
                          and self.robot_waiting[r.robot_id] >= 12]
            for contender in sorted(contenders, key=lambda r: r.robot_id, reverse=True):
                if contender.robot_id in forced_sidestep:
                    continue
                choices = [p for p in self.neighbors(contender.position)
                           if p not in occupied_now and p not in active_goals]
                choices.sort(key=lambda p: (p in all_task_goals, p))
                if choices:
                    forced_sidestep[contender.robot_id] = choices[0]
                    break

        count = len(self.robots)
        rotation = (self.time_step - 1) % count if count else 0
        rotated = self.robots[rotation:] + self.robots[:rotation]
        rotated.sort(
            key=lambda r: (
                0 if r.robot_id in displaced_idle or r.robot_id in forced_sidestep else 1,
                0 if r.carrying_package else 1,
                -getattr(r.current_task, 'priority', 0),
                0 if r.goal is not None else 1,
            )
        )

        table = ReservationTable()
        planned_next = {}
        unplanned = {r.position for r in self.robots}
        old_positions = {r.robot_id: r.position for r in self.robots}

        for robot in rotated:
            unplanned.remove(robot.position)
            if robot.robot_id in forced_sidestep:
                path = [robot.position, forced_sidestep[robot.robot_id]]
            elif robot.robot_id in displaced_idle:
                # Reserve the complete idle relocation, including its future
                # parking cell, so an active robot can safely enter its old cell.
                path = [robot.position, displaced_idle[robot.robot_id]]
            elif robot.goal is None:
                path = [robot.position]
            else:
                self.cooperative_plans += 1
                path = space_time_astar(
                    self.environment, robot.position, robot.goal,
                    reservations=table, horizon=self.horizon,
                    static_blocked=unplanned,
                )
                if path is None:
                    path = [robot.position]

            intended = path[1] if len(path) > 1 else robot.position
            if table.vertex_reserved(1, intended):
                raise RuntimeError('Cooperative planner: reserved target conflict')
            table.reserve_path(path, self.horizon)
            planned_next[robot.robot_id] = intended

        # Atomic synchronous movement: validate before changing any position.
        destinations = list(planned_next.values())
        if len(destinations) != len(set(destinations)):
            raise RuntimeError('Cooperative planner: vertex collision')
        for robot in self.robots:
            start = old_positions[robot.robot_id]
            dest = planned_next[robot.robot_id]
            if not self.is_free_cell(dest):
                raise RuntimeError('Cooperative planner: obstacle collision')
            step_length = abs(start[0] - dest[0]) + abs(start[1] - dest[1])
            if step_length > 1:
                raise RuntimeError('Cooperative planner: non-adjacent move')
            for other in self.robots:
                if other.robot_id == robot.robot_id:
                    continue
                if (dest == old_positions[other.robot_id]
                        and planned_next[other.robot_id] == start):
                    raise RuntimeError('Cooperative planner: edge swap')

        for robot in self.robots:
            dest = planned_next[robot.robot_id]
            if dest == robot.position:
                if robot.goal is not None:
                    self.robot_waiting[robot.robot_id] += 1
                    self.cooperative_waits += 1
            else:
                robot.position = dest
                self.robot_distance[robot.robot_id] += 1
                self.total_distance += 1
            # Replan on the next tick. Assignment may already have provided a
            # noncooperative robot.path; do not reuse it in this experiment.
            robot.path = []
            self.process_robot_task(robot)

        positions = [r.position for r in self.robots]
        if (len(set(positions)) != len(positions)
                or set(positions) & set(self.environment.dynamic_obstacles)):
            self.collision_count += 1
            raise RuntimeError('Cooperative planner: final collision')

        self.history.append({
            'step': self.time_step,
            'positions': positions.copy(),
            'dynamic_obstacles': self.environment.dynamic_obstacles.copy(),
            'completed_tasks': [r.completed_tasks for r in self.robots],
            'tasks': [
                {'task_id': t.task_id, 'status': t.status,
                 'assigned_robot': t.assigned_robot}
                for t in self.tasks
            ],
            'total_distance': self.total_distance,
            'astar_calls': self.astar_calls,
            'yield_events': self.yield_events,
            'yield_moves': self.yield_moves,
            'cooperative_plans': self.cooperative_plans,
        })
