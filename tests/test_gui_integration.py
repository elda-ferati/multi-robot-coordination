"""Run through real Tk controls with the window withdrawn."""

import csv
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import algorithm_comparison
import gui


class BackendIntegrationTests(unittest.TestCase):
    def test_gui_warehouse_factory_runs_to_completion(self):
        gui.torch.set_num_threads(2)
        for planner, (planner_class, _) in gui.PLANNERS.items():
            allocator = (gui.allocate_marl_dynamic if planner_class is None
                         else gui.allocate_tasks_hungarian_v4)
            with self.subTest(planner=planner):
                sim, generator = gui.create_scenario(100, planner, allocator=allocator)
                with patch.object(gui.simulation, 'allocate_tasks', allocator):
                    for _ in range(gui.MAX_STEPS):
                        sim.step()
                        if sim.time_step <= 50:
                            generator.update()
                        if len(sim.tasks) == 40 and all(t.status == 'completed' for t in sim.tasks):
                            break
                self.assertEqual(sum(t.status == 'completed' for t in sim.tasks), 40)
                self.assertEqual(sim.collision_count, 0)
                if planner_class is not None:
                    self.assertGreater(sim.cooperative_plans, 0)
                if isinstance(sim, gui.RecoveringEventTriggered):
                    self.assertGreater(sim.reused_ticks, 0)
                if planner_class is gui.RobustEventTriggered:
                    self.assertIs(sim.allocator, gui.allocate_tasks_hungarian_v4)
                print(planner, sim.time_step, sim.total_distance, flush=True)


class GuiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.app = gui.WarehouseGUI(self.root)

    def test_planner_controls_reset_and_delivery(self):
        app = self.app
        with patch.object(gui.messagebox, 'showerror', side_effect=AssertionError):
            for planner, (planner_class, _) in gui.PLANNERS.items():
                with self.subTest(planner=planner):
                    app.planner.set(planner)
                    app.select_planner(None)
                    if planner_class is None:
                        self.assertIs(type(app.sim), gui.simulation.Simulation)
                    else:
                        self.assertIs(type(app.sim), planner_class)
                        self.assertTrue(app.algo_combo.instate(('disabled',)))
                        self.assertEqual(app.algorithm.get(), 'Hungarian V4')
                    app.start()
                    app.pause()
                    self.assertIsNone(app.after_id)
                    self.assertEqual(app.sim.time_step, 1)
                    app.single_step()
                    self.assertEqual(app.sim.time_step, 2)
                    old_sim = app.sim
                    app.reset()
                    self.assertIsNot(app.sim, old_sim)
                    self.assertEqual(app.sim.time_step, 0)
                    self.assertEqual(app.sim.tasks, [])
                    if planner_class is gui.RobustEventTriggered:
                        self.assertEqual(app.sim.corridor_admissions, 0)
                        self.assertEqual(app.sim.reused_ticks, 0)
                    while not app.finished:
                        app.single_step()
                    summary = app.result_snapshot['summary']
                    self.assertTrue(summary['success'], summary)
                    self.assertEqual(summary['planner'], planner)
                    self.assertEqual(summary['completed_tasks'], 40)
                    self.assertEqual(summary['collisions'], 0)
                    if planner_class is not None:
                        self.assertGreater(summary['space_time_calls'], 0)
                    if isinstance(app.sim, gui.RecoveringEventTriggered):
                        self.assertGreater(summary['reused_ticks'], 0)
                    if planner_class is gui.RobustEventTriggered:
                        self.assertEqual(summary['corridor_admissions'], app.sim.corridor_admissions)
                        self.assertEqual(summary['corridor_interventions'], app.sim.corridor_interventions)
                        self.assertEqual(summary['goal_rotations'], app.sim.goal_rotations)
                        self.assertEqual(int(app.metrics['corridor_admissions'].cget('text')),
                                         app.sim.corridor_admissions)
                        self.assertTrue(app.summary_window.winfo_exists())
                    print(planner, summary['algorithm'], summary['simulation_steps'], flush=True)
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / 'warehouse.csv'
                with patch.object(gui.filedialog, 'asksaveasfilename', return_value=str(destination)):
                    with patch.object(gui.messagebox, 'showinfo'):
                        with patch.object(gui.messagebox, 'showerror', side_effect=AssertionError):
                            app.export_results()
                with destination.open(encoding='utf-8-sig', newline='') as file:
                    exported = next(csv.DictReader(file))
                self.assertEqual(exported['planner'], app.planner.get())
                self.assertGreater(int(exported['reused_ticks']), 0)
                self.assertEqual(exported['algorithm'], 'Hungarian V4')
                self.assertEqual(int(exported['corridor_admissions']), app.sim.corridor_admissions)
                self.assertEqual(int(exported['corridor_interventions']), app.sim.corridor_interventions)
                self.assertEqual(int(exported['goal_rotations']), app.sim.goal_rotations)
                self.assertTrue(destination.with_name('warehouse_tasks.csv').is_file())
            with patch.object(algorithm_comparison, 'open_comparison',
                              wraps=algorithm_comparison.open_comparison) as comparison:
                app.open_algorithm_comparison()
                self.assertTrue(comparison.called)

    def test_scaled_warehouse_and_unsupported_pair(self):
        self.app.scenario.set('30 × 30 · 10 robots')
        self.app.reset()
        self.assertEqual(len(self.app.sim.robots), 10)
        self.assertEqual(len(self.app.robot_labels), 10)
        self.assertEqual(self.app.sim.environment.rows, 30)
        for name, (planner_class, _) in gui.PLANNERS.items():
            if planner_class is not None:
                with self.subTest(planner=name), self.assertRaisesRegex(ValueError, 'Hungarian V4'):
                    gui.create_scenario(100, name, allocator=gui.allocate_marl_dynamic)


if __name__ == '__main__':
    unittest.main()
