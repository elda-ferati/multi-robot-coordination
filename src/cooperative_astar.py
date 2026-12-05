"""Experimental space-time A* planner for the grid robot simulator.

A path is a list of (row, col) positions including the current position.
Time index 0 is the current state; time index 1 is the next simulation step.
The planner never assumes future positions of moving obstacles: the caller
must replan after obstacles move. This is prioritized planning, not optimal MAPF.
"""

import heapq
from collections import deque
from itertools import count


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class ReservationTable:
    def __init__(self):
        self.vertices = set()  # (time, position)
        self.edges = set()     # (time, from_position, to_position)

    def reserve_path(self, path, horizon):
        if not path:
            raise ValueError('Cannot reserve empty path')
        for t in range(horizon + 1):
            position = path[min(t, len(path) - 1)]
            self.vertices.add((t, position))
            if t:
                previous = path[min(t - 1, len(path) - 1)]
                self.edges.add((t, previous, position))

    def vertex_reserved(self, time, position):
        return (time, position) in self.vertices

    def edge_swap_reserved(self, time, source, destination):
        return (time, destination, source) in self.edges


def space_time_astar(environment, start, goal, reservations=None, horizon=12,
                     static_blocked=()):
    """Find a safe goal-reaching path, or a best-effort horizon prefix.

    `static_blocked` is used for robots not yet planned, which are treated as
    stationary during this tick. Returns None if start is invalid or trapped.
    A resulting path can contain waits (repeated consecutive positions).
    """
    if horizon < 1:
        raise ValueError('horizon must be >= 1')
    reservations = reservations or ReservationTable()
    blocked = set(static_blocked)
    if (not environment.is_valid_position(*start)
            or not environment.is_valid_position(*goal)
            or environment.grid[start[0]][start[1]] != 0
            or environment.grid[goal[0]][goal[1]] != 0):
        return None
    if start == goal:
        return [start]

    # Exact grid distance accounts for shelf walls and avoids Manhattan
    # local minima on horizon-limited plans.
    grid_distance = {goal: 0}
    queue = deque([goal])
    while queue:
        current = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (current[0] + dr, current[1] + dc)
            if (environment.is_valid_position(*nb)
                    and environment.grid[nb[0]][nb[1]] == 0
                    and nb not in grid_distance):
                grid_distance[nb] = grid_distance[current] + 1
                queue.append(nb)
    if start not in grid_distance:
        return None

    sequence = count()
    root = (start, 0)
    frontier = [(manhattan(start, goal), 0, next(sequence), root)]
    distance = {root: 0}
    parent = {}
    # Partial-path preference: minimize remaining Manhattan distance first,
    # then prefer reaching that distance at the later horizon endpoint.
    best = root
    best_key = (grid_distance[start], 0)
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))

    while frontier:
        _, cost, _, state = heapq.heappop(frontier)
        if cost != distance.get(state):
            continue
        position, t = state
        score = (grid_distance.get(position, float("inf")), -t)
        if score < best_key:
            best, best_key = state, score
        if position == goal:
            best = state
            break
        if t >= horizon:
            continue
        for dr, dc in directions:
            candidate = (position[0] + dr, position[1] + dc)
            next_t = t + 1
            if not environment.is_valid_position(*candidate):
                continue
            if environment.grid[candidate[0]][candidate[1]] != 0:
                continue
            if candidate in blocked:
                continue
            if reservations.vertex_reserved(next_t, candidate):
                continue
            if reservations.edge_swap_reserved(next_t, position, candidate):
                continue
            next_state = (candidate, next_t)
            new_cost = cost + 1
            if new_cost < distance.get(next_state, float('inf')):
                distance[next_state] = new_cost
                parent[next_state] = state
                priority = new_cost + manhattan(candidate, goal)
                heapq.heappush(frontier, (priority, new_cost, next(sequence), next_state))

    path = [best[0]]
    while best in parent:
        best = parent[best]
        path.append(best[0])
    return path[::-1]
