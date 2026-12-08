import unittest

from robust_event_triggered import RobustEventTriggered, bridge_corridor
from stress_event_triggered import fixture, run, warehouse


class RobustCoordinationTests(unittest.TestCase):
    def corridor(self):
        sim = RobustEventTriggered(5, 11)
        for row in range(5):
            for col in range(3, 8):
                if row != 2 and (row, col) != (1, 5):
                    sim.environment.add_obstacle(row, col)
        return sim

    def advance(self, sim, ticks):
        for _ in range(ticks):
            starts = {r.robot_id: r.position for r in sim.robots}
            sim.step()
            ends = {r.robot_id: r.position for r in sim.robots}
            self.assertIsNone(sim._validate(starts, ends))

    def test_urgent_entrant_wins_and_opposing_traffic_finishes(self):
        sim = self.corridor()
        self.assertTrue(sim.add_robot(1, (2, 2)))
        self.assertTrue(sim.add_robot(2, (2, 8)))
        # Assign locally so the fixture tests coordination, not allocator ties.
        self.assertTrue(sim.add_task(1, (2, 2), (2, 9), 1))
        self.assertTrue(sim.add_task(2, (2, 8), (2, 1), 3))
        for robot, task in zip(sim.robots, sim.tasks):
            self.assertTrue(robot.assign_task(task, sim.environment))
        self.advance(sim, 1)
        self.assertEqual(sim._crossing[0], 2)
        self.advance(sim, 28)
        self.assertTrue(all(t.status == "completed" for t in sim.tasks))
        self.assertEqual(sim.collision_count, 0)

    def test_idle_robot_moves_out_of_transit_cell(self):
        sim = self.corridor()
        self.assertTrue(sim.add_robot(1, (2, 2)))
        self.assertTrue(sim.add_robot(2, (2, 5)))
        self.assertTrue(sim.add_task(1, (2, 2), (2, 9), 3))
        self.advance(sim, 15)
        self.assertEqual(sim.tasks[0].status, "completed")
        self.assertEqual(sim.robots[1].position, (1, 5))

    def test_eight_tick_cycle_regression(self):
        name, seed = "idle_blockers", 94400
        result = run(RobustEventTriggered, warehouse(name, seed), seed, 360, name)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["completed"], 24)
        self.assertEqual(result["repeated_motion"], 0)

    def test_fully_occupied_ring_rotates(self):
        name = "saturated_cycle"
        result = run(RobustEventTriggered, fixture(name), 0, 40, name)
        self.assertTrue(result["success"], result)
        self.assertEqual((result["completed"], result["ticks"], result["distance"]), (4, 1, 4))

    def test_full_two_cell_swap_waits_safely(self):
        sim = RobustEventTriggered(1, 2)
        for rid in (1, 2):
            self.assertTrue(sim.add_robot(rid, (0, rid - 1)))
            self.assertTrue(sim.assign_goal(rid, (0, 2 - rid)))
        self.advance(sim, 20)
        self.assertEqual([r.position for r in sim.robots], [(0, 0), (0, 1)])
        self.assertEqual(sim.goal_rotations, 0)
        self.assertEqual(sim.total_distance, 0)

    def test_obstacle_blocks_crossing_until_it_moves(self):
        sim = self.corridor()
        self.assertTrue(sim.add_robot(1, (2, 2)))
        self.assertTrue(sim.add_task(1, (2, 2), (2, 9), 3))
        self.advance(sim, 1)
        self.assertEqual(sim.robots[0].position, (2, 3))
        sim.environment.move_dynamic_obstacles = lambda blocked_positions: None
        self.assertTrue(sim.environment.add_dynamic_obstacle(2, 4))
        self.advance(sim, 2)
        self.assertEqual(sim.robots[0].position, (2, 3))
        self.assertTrue(sim.environment.remove_random_dynamic_obstacle())
        self.advance(sim, 15)
        self.assertEqual(sim.tasks[0].status, "completed")

    def test_pickup_inside_corridor_can_reverse_direction(self):
        sim = self.corridor()
        self.assertTrue(sim.add_robot(1, (2, 2)))
        self.assertTrue(sim.add_task(1, (2, 5), (2, 1), 3))
        self.advance(sim, 3)
        self.assertTrue(sim.robots[0].carrying_package)
        self.advance(sim, 1)
        self.assertEqual(sim.robots[0].position, (2, 4))
        self.advance(sim, 8)
        self.assertEqual(sim.tasks[0].status, "completed")

    def test_fresh_instance_has_no_reservations_or_recovery_state(self):
        sim = self.corridor()
        self.assertTrue(sim.add_robot(1, (2, 2)))
        self.assertTrue(sim.assign_goal(1, (2, 9)))
        self.advance(sim, 2)
        self.assertIsNotNone(sim._crossing)
        reset = self.corridor()
        self.assertIsNone(reset._crossing)
        self.assertIsNone(reset._corridor)
        self.assertFalse(reset._moves)
        self.assertFalse(reset.rebuild_reasons)
        self.assertEqual(reset.corridor_admissions, 0)

    def test_open_room_has_no_bridge_corridor(self):
        self.assertEqual(bridge_corridor([[0] * 8 for _ in range(8)]), ())


if __name__ == "__main__":
    unittest.main()
