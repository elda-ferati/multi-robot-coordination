"""Opt-in event-triggered planner with recovery for repeating fleet motion."""

from collections import deque

from event_triggered_cooperative import EventTriggeredCooperative
from pathfinding import astar


class RecoveringEventTriggered(EventTriggeredCooperative):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._recent_positions = deque(maxlen=24)
        self._escape_robot = None
        self._escape_objective = None
        self._escape_ticks = 0
        self.livelock_recoveries = 0
        self.escape_searches = 0

    def _next_moves(self, starts, objectives):
        if objectives != self._objectives:
            self._recent_positions.clear()
        if self._escape_robot is not None and (
            objectives.get(self._escape_robot) != self._escape_objective
            or self._escape_ticks >= 2 * (self.environment.rows + self.environment.cols)
        ):
            self._escape_robot = None
            self._recent_positions.clear()

        signature = tuple(starts.values())
        repeat = False
        if not self._recent_positions or signature != self._recent_positions[-1]:
            if self._escape_robot is None and signature in self._recent_positions:
                # One return with a stalled robot, or two returns even if all
                # robots are moving and their individual wait counters reset.
                repeat = (self._recent_positions.count(signature) >= 2 or any(
                    n >= self._stall_ticks for n in self.consecutive_no_progress.values()
                ))
            self._recent_positions.append(signature)

        if repeat or self._escape_robot is not None:
            destinations = self._escape_move(starts, objectives)
            if destinations is not None:
                if repeat:
                    self.livelock_recoveries += 1
                    self._escape_ticks = 0
                self._escape_ticks += 1
                self._moves.clear()
                self._objectives = objectives
                self.rebuild_reasons["cycle_escape"] += 1
                issue = self._validate(starts, destinations)
                if issue is not None:
                    raise RuntimeError(f"Invalid cycle escape move: {issue}")
                return destinations
        return super()._next_moves(starts, objectives)

    def _escape_move(self, starts, objectives):
        # Serialize goal progress temporarily. Follow one selected robot's path
        # and move each blocker toward a vacancy before entering its old cell.
        active = sorted((r for r in self.robots if r.goal is not None), key=lambda r: (
            r.robot_id != self._escape_robot,
            not r.carrying_package,
            -getattr(r.current_task, "priority", 0),
            -self.consecutive_no_progress[r.robot_id],
            r.robot_id,
        ))
        occupied = {position: rid for rid, position in starts.items()}
        for robot in active:
            self.escape_searches += 1
            route = astar(self.environment, robot.position, robot.goal)
            if route is None or len(route) < 2:
                continue
            chain = self._vacancy_chain(route[1], robot.position, occupied, set(route))
            if not chain:
                continue
            moves = starts.copy()
            moves[robot.robot_id] = chain[0]
            for source, target in zip(chain, chain[1:]):
                moves[occupied[source]] = target
            self._escape_robot = robot.robot_id
            self._escape_objective = objectives[robot.robot_id]
            return moves
        self._escape_robot = None
        return None

    def _vacancy_chain(self, first, source, occupied, route):
        visited = {source, first}
        queue = deque([(first,)])
        while queue:
            path = queue.popleft()
            cell = path[-1]
            if cell not in occupied:
                return path
            for neighbor in sorted(self.neighbors(cell), key=lambda p: (p in route, p)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((*path, neighbor))
        return None
