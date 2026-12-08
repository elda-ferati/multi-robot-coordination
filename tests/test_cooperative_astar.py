"""Run from project root: .\\.venv\\Scripts\\python.exe -m tests.test_cooperative_astar"""

from cooperative_astar import ReservationTable, space_time_astar
from cooperative_simulation import CooperativeSimulation
from environment import GridEnvironment


def test_vertex_reservation():
    env = GridEnvironment(3, 4)
    reservations = ReservationTable()
    reservations.reserve_path([(1, 1), (1, 2), (1, 3)], 5)
    path = space_time_astar(env, (0, 2), (2, 2), reservations, horizon=6)
    assert path is not None
    assert path[1] != (1, 2), path


def test_edge_swap_reservation():
    env = GridEnvironment(2, 3)
    reservations = ReservationTable()
    reservations.reserve_path([(0, 1), (0, 0)], 4)
    path = space_time_astar(env, (0, 0), (0, 1), reservations, horizon=5)
    assert path is not None
    assert path[1] != (0, 1), path


def test_simultaneous_robots():
    sim = CooperativeSimulation(7, 7)
    assert sim.add_robot(1, (0, 0))
    assert sim.add_robot(2, (0, 6))
    assert sim.add_robot(3, (6, 0))
    assert sim.assign_goal(1, (6, 6))
    assert sim.assign_goal(2, (6, 0))
    assert sim.assign_goal(3, (0, 6))
    for _ in range(60):
        before = {r.robot_id: r.position for r in sim.robots}
        sim.step()
        after = {r.robot_id: r.position for r in sim.robots}
        assert len(set(after.values())) == len(after)
        for a, pa in before.items():
            for b, pb in before.items():
                if a != b:
                    assert not (after[a] == pb and after[b] == pa)
    assert all(r.position == r.goal for r in sim.robots)


def test_dynamic_obstacle():
    sim = CooperativeSimulation(8, 8)
    assert sim.add_robot(1, (0, 0))
    assert sim.add_robot(2, (7, 7))
    assert sim.environment.add_dynamic_obstacle(3, 3)
    assert sim.assign_goal(1, (7, 0))
    assert sim.assign_goal(2, (0, 7))
    for _ in range(30):
        sim.step()
        assert not (set(r.position for r in sim.robots)
                    & set(sim.environment.dynamic_obstacles))


if __name__ == '__main__':
    for test in (test_vertex_reservation, test_edge_swap_reservation,
                 test_simultaneous_robots, test_dynamic_obstacle):
        test()
        print('PASS:', test.__name__)
    print('All Cooperative A* safety smoke tests passed.')
