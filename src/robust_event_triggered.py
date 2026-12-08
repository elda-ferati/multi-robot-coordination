"""Opt-in recovery revision with bridge-corridor admission and goal rotations."""

from itertools import pairwise

from recovery_event_triggered import RecoveringEventTriggered
from pathfinding import astar


def bridge_corridor(grid):
    """Find the longest bridge chain between room entrances on the static grid."""
    cells = {(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value != 1}
    graph = {p: tuple(q for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0))
                      if (q := (p[0] + dr, p[1] + dc)) in cells)
             for p in cells}
    bridges = {p: set() for p in cells}
    entered, low = {}, {}
    for root in sorted(cells):
        if root in entered:
            continue
        entered[root] = low[root] = len(entered)
        stack = [(root, None, iter(graph[root]))]
        while stack:
            node, parent, neighbors = stack[-1]
            neighbor = next(neighbors, None)
            if neighbor is None:
                stack.pop()
                if parent is not None:
                    low[parent] = min(low[parent], low[node])
                    if low[node] > entered[parent]:
                        bridges[node].add(parent)
                        bridges[parent].add(node)
            elif neighbor != parent:
                if neighbor in entered:
                    low[node] = min(low[node], entered[neighbor])
                else:
                    entered[neighbor] = low[neighbor] = len(entered)
                    stack.append((neighbor, node, iter(graph[neighbor])))
    entrances = {p for p in cells if bridges[p] and len(graph[p]) - len(bridges[p]) >= 2}
    best = ()
    for entrance in sorted(entrances):
        stack = [(entrance,)]
        while stack:
            path = stack.pop()
            if len(path) > 1 and path[-1] in entrances:
                if len(path) >= 5 and len(path) > len(best):
                    best = path
                continue
            stack.extend((*path, q) for q in sorted(bridges[path[-1]]) if q not in path)
    return best


class RobustEventTriggered(RecoveringEventTriggered):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._corridor = None
        self._crossing = None
        self._crossing_goal = None
        self.corridor_admissions = 0
        self.corridor_interventions = 0
        self.goal_rotations = 0

    def _goal_cycle(self, starts, objectives):
        occupied = {p: rid for rid, p in starts.items()}
        successor = {}
        for rid, source in starts.items():
            goal = objectives[rid][0]
            if goal in occupied and goal in self.neighbors(source):
                successor[rid] = occupied[goal]
        checked = set()
        for rid in successor:
            chain = {}
            while rid in successor and rid not in checked and rid not in chain:
                chain[rid] = len(chain)
                rid = successor[rid]
            if rid in chain:
                cycle = list(chain)[chain[rid]:]
                if len(cycle) >= 4:
                    return {member: starts[successor[member]] for member in cycle}
            checked.update(chain)
        return {}

    def _next_moves(self, starts, objectives):
        if self._corridor is None:
            self._corridor = bridge_corridor(self.environment.grid)
        rotation = self._goal_cycle(starts, objectives)
        if rotation:
            self.goal_rotations += 1
            return self._checked_override(starts, objectives, starts | rotation, "goal_rotation")
        previous_reuse = self.reused_ticks
        destinations = super()._next_moves(starts, objectives)
        if not self._corridor:
            return destinations
        restricted = self._corridor_moves(starts, objectives, destinations)
        if restricted == destinations:
            return destinations
        self.reused_ticks = previous_reuse
        self.corridor_interventions += 1
        return self._checked_override(starts, objectives, restricted, "corridor")

    def _checked_override(self, starts, objectives, destinations, reason):
        issue = self._validate(starts, destinations)
        if issue is not None:
            raise RuntimeError(f"Invalid {reason} move: {issue}")
        self._moves.clear()
        self._recent_positions.clear()
        self._escape_robot = None
        self._objectives = objectives
        self.rebuild_reasons[reason] += 1
        return destinations

    def _corridor_moves(self, starts, objectives, proposals):
        corridor = self._corridor
        interior = set(corridor[1:-1])
        if self._crossing:
            owner = self._crossing[0]
            if starts[owner] not in interior or objectives[owner] != self._crossing_goal:
                self._crossing = None
        occupied = {p: rid for rid, p in starts.items()}
        inside = [rid for rid, cell in starts.items() if cell in interior]
        forced = {}
        if self._crossing is None and inside:
            rid = inside[0]
            position = starts[rid]
            exits = [p for p in self.neighbors(position) if p not in corridor and p not in occupied]
            if objectives[rid][0] is None and exits:
                forced[rid] = min(exits)
            else:
                goal = objectives[rid][0]
                index = corridor.index(position)
                if goal is None:
                    direction = -1 if index <= len(corridor) // 2 else 1
                    self._crossing = rid, direction
                else:
                    target = proposals[rid]
                    if target == position:
                        route = astar(self.environment, position, goal)
                        target = route[1] if route and len(route) > 1 else position
                    if target in corridor and target != position:
                        self._crossing = rid, 1 if corridor.index(target) > index else -1
                self._crossing_goal = objectives[rid]

        if self._crossing is None and not inside:
            entrants = [r for r in self.robots if proposals[r.robot_id] in interior
                        and r.goal is not None]
            if entrants:
                winner = min(entrants, key=lambda r: (
                    -getattr(r.current_task, "priority", 0),
                    -self.consecutive_no_progress[r.robot_id], r.robot_id,
                ))
                rid = winner.robot_id
                if starts[rid] in (corridor[0], corridor[-1]):
                    direction = 1 if starts[rid] == corridor[0] else -1
                else:
                    entry = proposals[rid]
                    route = astar(self.environment, entry, winner.goal)
                    direction = (1 if route and len(route) > 1 and route[1] in corridor
                                 and corridor.index(route[1]) > corridor.index(entry) else -1)
                self._crossing = rid, direction
                self._crossing_goal = objectives[rid]
                self.corridor_admissions += 1

        permitted = self._crossing[0] if self._crossing else None
        if self._crossing and starts[permitted] in interior:
            position = starts[permitted]
            goal = objectives[permitted][0]
            target = (goal if goal not in corridor and goal in self.neighbors(position)
                      else corridor[corridor.index(position) + self._crossing[1]])
            chain = (self._vacancy_chain(target, position, occupied, interior)
                     if self.is_free_cell(target) else None)
            forced[permitted] = position
            if chain:
                forced[permitted] = target
                for source, destination in pairwise(chain):
                    forced[occupied[source]] = destination

        moves = {
            rid: starts[rid] if (rid != permitted and target in interior
                                 and starts[rid] not in interior) else target
            for rid, target in proposals.items()
        } | forced
        return self._resolve_overrides(starts, moves, forced)

    @staticmethod
    def _resolve_overrides(starts, moves, forced):
        """Cancel displaced proposals and any moves depending on their departure."""
        while True:
            destinations = {}
            edges = {}
            canceled = set()
            for rid, target in moves.items():
                source = starts[rid]
                other = destinations.get(target)
                if other is not None:
                    if rid in forced or source == target:
                        canceled.add(other)
                    elif other in forced or starts[other] == target:
                        canceled.add(rid)
                    else:
                        canceled.add(rid)
                destinations[target] = rid
                reverse = edges.get((target, source)) if target != source else None
                if reverse is not None:
                    canceled.add(reverse if rid in forced else rid)
                edges[source, target] = rid
            if not canceled:
                return moves
            if any(rid in forced or moves[rid] == starts[rid] for rid in canceled):
                # The forced vacancy chain is valid with everyone else waiting.
                return starts | forced
            for rid in canceled:
                moves[rid] = starts[rid]
