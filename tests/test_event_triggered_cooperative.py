import unittest
from unittest.mock import patch

from event_triggered_cooperative import EventTriggeredCooperative


def no_allocation(robots, tasks, environment):
    pass


class EventTriggeredCooperativeTests(unittest.TestCase):
    def make_line(self, reuse_window=4):
        sim = EventTriggeredCooperative(1, 9, allocator=no_allocation,
                                        reuse_window=reuse_window)
        self.assertTrue(sim.add_robot(1, (0, 0)))
        self.assertTrue(sim.assign_goal(1, (0, 8)))
        return sim

    def test_reuses_then_expires(self):
        sim = self.make_line()
        for _ in range(5):
            sim.step()
        self.assertEqual(sim.robots[0].position, (0, 5))
        self.assertEqual(sim.reused_ticks, 3)
        self.assertEqual(sim.cooperative_plans, 2)
        self.assertEqual(sim.rebuild_reasons, {"initial": 1, "reservations_expired": 1})

    def test_obstacle_invalidates_cached_next_move(self):
        sim = self.make_line()
        sim.step()
        sim.environment.move_dynamic_obstacles = lambda blocked_positions: None
        self.assertTrue(sim.environment.add_dynamic_obstacle(0, 2))
        sim.step()
        self.assertEqual(sim.robots[0].position, (0, 1))
        self.assertEqual(sim.rebuild_reasons["obstacle"], 1)
        self.assertEqual(sim.reused_ticks, 0)

    def test_pickup_switches_goal_and_rebuilds(self):
        sim = EventTriggeredCooperative(1, 7, allocator=no_allocation)
        self.assertTrue(sim.add_robot(1, (0, 0)))
        self.assertTrue(sim.add_task(1, (0, 1), (0, 6)))
        robot = sim.robots[0]
        self.assertTrue(robot.assign_task(sim.tasks[0], sim.environment))
        sim.step()
        self.assertTrue(robot.carrying_package)
        sim.step()
        self.assertEqual(robot.position, (0, 2))
        self.assertEqual(sim.rebuild_reasons["objective_change"], 1)

    def test_real_urgent_preemption_invalidates_plan(self):
        sim = EventTriggeredCooperative(1, 12)
        self.assertTrue(sim.add_robot(1, (0, 0)))
        self.assertTrue(sim.add_task(1, (0, 7), (0, 11), priority=1))
        sim.step()
        self.assertTrue(sim.add_task(2, (0, 0), (0, 2), priority=3))
        sim.step()
        self.assertEqual(sim.rebuild_reasons["objective_change"], 1)
        self.assertIs(sim.robots[0].current_task, sim.tasks[1])
        self.assertEqual(sim.tasks[0].status, "pending")
        self.assertEqual(sim.robots[0].position, (0, 0))

    def test_no_progress_is_consecutive_and_triggers_rebuild(self):
        sim = self.make_line()
        sim.step()
        sim.environment.move_dynamic_obstacles = lambda blocked_positions: None
        self.assertTrue(sim.environment.add_dynamic_obstacle(0, 2))
        for _ in range(12):
            sim.step()
        self.assertEqual(sim.consecutive_no_progress[1], 12)
        sim.step()
        self.assertEqual(sim.rebuild_reasons["no_progress"], 1)
        sim.environment.move_dynamic_obstacles = (
            lambda blocked_positions: sim.environment.remove_random_dynamic_obstacle()
        )
        sim.step()
        self.assertEqual(sim.consecutive_no_progress[1], 0)
        self.assertEqual(sim.robot_waiting[1], 13)

    def test_invalid_rebuilt_moves_leave_all_robot_positions_unchanged(self):
        for targets, issue in (
            ({1: (0, 1), 2: (0, 1)}, "vertex_conflict"),
            ({1: (0, 1), 2: (0, 0)}, "edge_swap"),
        ):
            with self.subTest(issue=issue):
                sim = EventTriggeredCooperative(1, 4, allocator=no_allocation)
                self.assertTrue(sim.add_robot(1, (0, 0)))
                self.assertTrue(sim.add_robot(2, (0, 1)))
                with patch.object(sim, "_build_plan", side_effect=lambda _: sim._moves.append(targets)):
                    with self.assertRaisesRegex(RuntimeError, issue):
                        sim.step()
                self.assertEqual([r.position for r in sim.robots], [(0, 0), (0, 1)])
                self.assertEqual(sim.total_distance, 0)

    def test_conflicting_cached_move_is_rebuilt_before_commit(self):
        sim = EventTriggeredCooperative(2, 4, allocator=no_allocation)
        self.assertTrue(sim.add_robot(1, (0, 0)))
        self.assertTrue(sim.add_robot(2, (1, 0)))
        self.assertTrue(sim.assign_goal(1, (0, 3)))
        self.assertTrue(sim.assign_goal(2, (1, 3)))
        sim.step()
        sim._moves[0] = {1: (1, 1), 2: (0, 1)}
        sim.step()
        self.assertEqual(sim.rebuild_reasons["edge_swap"], 1)
        self.assertEqual([r.position for r in sim.robots], [(0, 2), (1, 2)])

    def test_idle_robot_vacates_a_goal_and_active_robot_can_follow(self):
        sim = EventTriggeredCooperative(2, 2, allocator=no_allocation)
        self.assertTrue(sim.add_robot(1, (0, 0)))
        self.assertTrue(sim.add_robot(2, (0, 1)))
        self.assertTrue(sim.assign_goal(1, (0, 1)))
        sim.step()
        self.assertEqual(sim.robots[0].position, (0, 1))
        self.assertEqual(sim.robots[1].position, (1, 1))
        self.assertIsNone(sim.robots[0].goal)

    def test_recovery_unblocks_aisle_before_cached_waits_can_livelock(self):
        sim = EventTriggeredCooperative(3, 5, allocator=no_allocation)
        for row in (0, 2):
            for col in range(5):
                if (row, col) != (0, 2):
                    sim.environment.add_obstacle(row, col)
        self.assertTrue(sim.add_robot(1, (1, 0)))
        self.assertTrue(sim.add_robot(2, (1, 2)))
        self.assertTrue(sim.assign_goal(1, (1, 4)))

        for _ in range(20):
            sim.step()
            if sim.robots[0].goal is None:
                break

        self.assertEqual(sim.robots[0].position, (1, 4))
        self.assertEqual(sim.robots[1].position, (0, 2))
        self.assertGreater(sim.rebuild_reasons["no_progress"], 0)
        self.assertEqual(sim.consecutive_no_progress[1], 0)
        self.assertEqual(sim.collision_count, 0)

    def test_mutual_goal_swap_uses_a_siding(self):
        sim = EventTriggeredCooperative(2, 2, allocator=no_allocation)
        self.assertTrue(sim.add_robot(1, (0, 0)))
        self.assertTrue(sim.add_robot(2, (0, 1)))
        self.assertTrue(sim.assign_goal(1, (0, 1)))
        self.assertTrue(sim.assign_goal(2, (0, 0)))
        for _ in range(8):
            sim.step()
        self.assertEqual([r.position for r in sim.robots], [(0, 1), (0, 0)])
        self.assertEqual(sim.collision_count, 0)


if __name__ == "__main__":
    unittest.main()
