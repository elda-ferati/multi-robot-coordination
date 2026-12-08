"""Opt-in rolling-horizon planner for the existing warehouse simulator."""

from collections import Counter, deque
from pathlib import Path
import sys
from time import process_time

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cooperative_astar import ReservationTable, space_time_astar
from cooperative_simulation_congestion_experimental import CooperativeSimulation


class EventTriggeredCooperative(CooperativeSimulation):
    def __init__(self, rows=10, cols=10, horizon=12, allocator=None, reuse_window=4):
        super().__init__(rows, cols, horizon=horizon, allocator=allocator)
        if reuse_window < 1:
            raise ValueError("reuse_window must be >= 1")
        self.reuse_window = min(reuse_window, horizon)
        self.reused_ticks = 0
        self.rebuild_reasons = Counter()
        self.consecutive_no_progress = Counter()
        self.planner_cpu_seconds = 0.0
        self._moves = deque()
        self._objectives = {}
        self._stall_ticks = 12

    @staticmethod
    def _objective(robot):
        task = robot.current_task
        return robot.goal, task.task_id if task is not None else None, robot.carrying_package

    def _validate(self, starts, destinations):
        claimed = set()
        edges = set()
        for robot_id, source in starts.items():
            target = destinations[robot_id]
            if not self.is_free_cell(target):
                return "obstacle"
            if abs(target[0] - source[0]) + abs(target[1] - source[1]) > 1:
                return "nonadjacent"
            if target in claimed:
                return "vertex_conflict"
            if source != target and (target, source) in edges:
                return "edge_swap"
            claimed.add(target)
            edges.add((source, target))
        return None

    def _recovery_moves(self, occupied):
        goals = {r.goal for r in self.robots if r.goal is not None}
        stations = {
            cell for task in self.tasks if task.status != "completed"
            for cell in (task.pickup, task.delivery)
        }
        stalled = [
            r for r in self.robots if r.goal is not None
            and self.consecutive_no_progress[r.robot_id] >= self._stall_ticks
        ]
        moves = {}
        claimed = set()

        def sidestep(robot, avoid_stations=False, away_from=()):
            if robot.robot_id in moves:
                return
            choices = [
                cell for cell in self.neighbors(robot.position)
                if cell not in occupied and cell not in goals and cell not in claimed
                and (not avoid_stations or cell not in stations)
            ]
            if choices:
                target = min(choices, key=lambda cell: (
                    cell in stations,
                    -min((abs(cell[0] - r.position[0]) + abs(cell[1] - r.position[1])
                          for r in away_from), default=0),
                    cell,
                ))
                moves[robot.robot_id] = target
                claimed.add(target)

        for robot in self.robots:
            if robot.goal is not None:
                continue
            if robot.position in goals:
                sidestep(robot)
            nearby = [
                r for r in stalled
                if abs(robot.position[0] - r.position[0])
                + abs(robot.position[1] - r.position[1]) <= 3
            ]
            if nearby:
                sidestep(robot, avoid_stations=True, away_from=nearby)

        by_position = {r.position: r for r in self.robots}
        for robot in self.robots:
            other = by_position.get(robot.goal)
            if other is not None and robot.robot_id > other.robot_id and other.goal == robot.position:
                sidestep(robot)

        for occupant in stalled:
            contenders = sorted(
                (r for r in stalled if r is not occupant and r.goal == occupant.position),
                key=lambda r: r.robot_id,
                reverse=True,
            )
            for contender in contenders:
                if contender.robot_id not in moves:
                    sidestep(contender)
                    if contender.robot_id in moves:
                        break
        return moves

    def _build_plan(self, starts):
        unplanned = set(starts.values())
        forced = self._recovery_moves(unplanned)
        rotation = (self.time_step - 1) % len(self.robots) if self.robots else 0
        order = self.robots[rotation:] + self.robots[:rotation]
        order.sort(key=lambda r: (
            r.robot_id not in forced,
            not r.carrying_package,
            -getattr(r.current_task, "priority", 0),
            r.goal is None,
        ))
        table = ReservationTable()
        paths = {}
        for robot in order:
            robot_id = robot.robot_id
            start = starts[robot_id]
            unplanned.remove(start)
            if robot_id in forced:
                path = [start, forced[robot_id]]
            elif robot.goal is None:
                path = [start]
            else:
                self.cooperative_plans += 1
                path = space_time_astar(self.environment, start, robot.goal,
                                        reservations=table, horizon=self.horizon,
                                        static_blocked=unplanned) or [start]
            table.reserve_path(path, self.horizon)
            paths[robot_id] = path

        # Recovery is a one-tick maneuver. Reassess the traffic after it moves.
        length = 1 if forced else self.reuse_window
        self._moves = deque(
            {rid: path[min(t, len(path) - 1)] for rid, path in paths.items()}
            for t in range(1, length + 1)
        )

    def _next_moves(self, starts, objectives):
        if not self._objectives and not self.rebuild_reasons:
            reason = "initial"
        elif objectives != self._objectives:
            reason = "objective_change"
        elif any(count >= self._stall_ticks for count in self.consecutive_no_progress.values()):
            reason = "no_progress"
        elif not self._moves:
            reason = "reservations_expired"
        else:
            reason = self._validate(starts, self._moves[0])

        if reason is not None:
            self.rebuild_reasons[reason] += 1
            self._build_plan(starts)
            issue = self._validate(starts, self._moves[0])
            if issue is not None:
                raise RuntimeError(f"Invalid rebuilt joint move: {issue}")
        else:
            self.reused_ticks += 1
        self._objectives = objectives
        return self._moves.popleft()

    def _process_arrival(self, robot):
        self.process_robot_task(robot)
        if robot.current_task is None and robot.goal == robot.position:
            robot.completed_tasks += 1
            robot.goal = None

    def step(self):
        self.time_step += 1
        starts = {r.robot_id: r.position for r in self.robots}
        self.environment.move_dynamic_obstacles(blocked_positions=set(starts.values()))
        self.allocator(self.robots, self.tasks, self.environment)
        for robot in self.robots:
            self._process_arrival(robot)

        objectives = {r.robot_id: self._objective(r) for r in self.robots}
        for robot_id, objective in objectives.items():
            if objective != self._objectives.get(robot_id) or objective[0] is None:
                self.consecutive_no_progress[robot_id] = 0

        started = process_time()
        try:
            destinations = self._next_moves(starts, objectives)
        finally:
            self.planner_cpu_seconds += process_time() - started

        for robot in self.robots:
            robot.position = destinations[robot.robot_id]

        for robot in self.robots:
            robot_id = robot.robot_id
            if robot.position != starts[robot_id]:
                self.robot_distance[robot_id] += 1
                self.total_distance += 1
                self.consecutive_no_progress[robot_id] = 0
            elif robot.goal is not None:
                self.robot_waiting[robot_id] += 1
                self.cooperative_waits += 1
                self.consecutive_no_progress[robot_id] += 1
            robot.path = []
            self._process_arrival(robot)

        self.history.append({
            "step": self.time_step,
            "positions": [r.position for r in self.robots],
            "dynamic_obstacles": self.environment.dynamic_obstacles.copy(),
            "completed_tasks": [r.completed_tasks for r in self.robots],
            "tasks": [
                {"task_id": t.task_id, "status": t.status, "assigned_robot": t.assigned_robot}
                for t in self.tasks
            ],
            "total_distance": self.total_distance,
            "astar_calls": self.astar_calls,
            "yield_events": self.yield_events,
            "yield_moves": self.yield_moves,
            "cooperative_plans": self.cooperative_plans,
        })
