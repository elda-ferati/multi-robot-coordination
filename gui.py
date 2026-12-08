import sys
import csv
import random
import tkinter as tk
from functools import lru_cache
from pathlib import Path
from tkinter import ttk, messagebox, filedialog

ROOT = Path(__file__).resolve().parent
# This file belongs in the project root, alongside src/ and models_v4_dynamic/.
sys.path.insert(0, str(ROOT / 'src'))

import torch
import simulation
from dynamic_tasks import DynamicTaskGenerator
from auction_allocation import allocate_tasks_auction
from hungarian_v3 import allocate_tasks_hungarian_v3
from hungarian_v4 import allocate_tasks_hungarian_v4
from marl_features_v2 import get_team_features
from marl_model_v2 import MARLQNetworkV2
from marl_task_policy_v4 import select_task_actions
from cooperative_simulation_congestion_experimental import CooperativeSimulation
from recovery_event_triggered import RecoveringEventTriggered
from robust_event_triggered import RobustEventTriggered
from experiments.scalability_benchmark import create_scenario as create_scaled_warehouse

GRID = 20
CELL = 30
MAX_STEPS = 500
COLORS = {
    'background': '#e2e8f0',
    'floor': '#f1f5f9',
    'shelf': '#475569',
    'robots': ['#2563eb', '#059669', '#7c3aed', '#be185d', '#0e7490',
               '#9a3412', '#4338ca', '#3f6212', '#a21caf', '#334155'],
    'dynamic': '#ef4444',
    'normal': '#eab308',
    'urgent': '#f97316',
    'delivery': '#22c55e',
}


@lru_cache(maxsize=1)
def load_dynamic_model():
    path = ROOT / 'models_v4_dynamic' / 'marl_v4_dynamic_episode_20.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = MARLQNetworkV2()
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model


def allocate_marl_dynamic(robots, tasks, environment):
    pending = sorted(
        (task for task in tasks if task.status == 'pending'),
        key=lambda task: (-task.priority, task.task_id),
    )
    idle = [
        robot for robot in robots
        if robot.current_task is None and robot.goal is None
    ]
    if not pending or not idle:
        return

    observations = {}
    for robot in sorted(idle, key=lambda r: r.robot_id):
        observations[robot.robot_id] = [
            {
                'task_id': task.task_id,
                'features': get_team_features(
                    robot, task, robots, tasks, environment
                ),
            }
            for task in pending[:8]
        ]

    actions = select_task_actions(load_dynamic_model(), observations)
    robot_lookup = {r.robot_id: r for r in robots}
    task_lookup = {t.task_id: t for t in tasks}

    for rid, tid in actions.items():
        if tid is None:
            continue
        task = task_lookup[tid]
        if task.status == 'pending':
            robot_lookup[rid].assign_task(task, environment)


ALGORITHMS = {
    'Auction': allocate_tasks_auction,
    'Hungarian V3': allocate_tasks_hungarian_v3,
    'Hungarian V4': allocate_tasks_hungarian_v4,
    'MARL Dynamic 20': allocate_marl_dynamic,
}


PLANNERS = {
    'Spatial A*': (None, 'Spatial A* with reactive collision avoidance. All four allocators are available.'),
    'Congestion-aware Cooperative A*': (
        CooperativeSimulation, 'Space-time reservations rebuilt each tick. Validated with Hungarian V4.',
    ),
    'Event-triggered A* with cycle recovery': (
        RecoveringEventTriggered,
        'Experimental. Reuses validated moves and shifts blockers when fleet motion repeats. Uses Hungarian V4.',
    ),
    'Robust Event-Triggered Cooperative A*': (
        RobustEventTriggered,
        'Opt-in. Adds controlled bridge-corridor entry and safe goal rotations. Uses Hungarian V4.',
    ),
}
SCENARIOS = {'20 × 20 · 5 robots': (20, 5), '20 × 20 · 8 robots': (20, 8),
             '30 × 30 · 10 robots': (30, 10)}
DEFAULT_PLANNER = next(iter(PLANNERS))
DEFAULT_SCENARIO = next(iter(SCENARIOS))


def create_scenario(seed, planner=DEFAULT_PLANNER, scenario=DEFAULT_SCENARIO, allocator=None):
    size, count = SCENARIOS[scenario]
    if size != GRID or count != 5:
        sim, _ = create_scaled_warehouse(seed, size, size, count)
    else:
        sim = create_default_warehouse(seed)
    planner_class, _ = PLANNERS[planner]
    if planner_class is not None:
        if allocator not in (None, allocate_tasks_hungarian_v4):
            raise ValueError('Cooperative planners require Hungarian V4 in this GUI')
        cooperative = planner_class(size, size, allocator=allocate_tasks_hungarian_v4)
        cooperative.environment = sim.environment
        for robot in sim.robots:
            if not cooperative.add_robot(robot.robot_id, robot.position):
                raise RuntimeError(f'Invalid starting cell for robot {robot.robot_id}')
        sim = cooperative
    generator = DynamicTaskGenerator(
        simulation=sim, seed=seed + 10000, interval=5, tasks_per_interval=4,
        urgent_probability=0.45, max_new_tasks=40,
    )
    return sim, generator


def create_default_warehouse(seed):
    random.seed(seed)
    sim = simulation.Simulation(rows=GRID, cols=GRID)

    for row in (5, 10, 15):
        for col in range(2, 18):
            if col % 6 not in (0, 1):
                sim.environment.add_obstacle(row, col)

    positions = [(0, 0), (0, 19), (19, 0), (19, 19), (9, 9)]
    for rid, position in enumerate(positions, 1):
        assert sim.add_robot(rid, position)

    for _ in range(5):
        for _attempt in range(100):
            row, col = random.randrange(GRID), random.randrange(GRID)
            if sim.environment.grid[row][col] != 0:
                continue
            if (row, col) in [r.position for r in sim.robots]:
                continue
            sim.environment.add_dynamic_obstacle(row, col)
            break

    return sim


class WarehouseGUI:
    def __init__(self, root):
        self.root = root
        self.root.title('Multi-Robot Coordination Simulator')
        self.root.geometry('1240x920')
        self.root.minsize(1050, 830)
        self.root.configure(bg=COLORS['background'])

        torch.set_num_threads(2)
        self.running = False
        self.finished = False
        self.sim = None
        self.generator = None
        self.after_id = None
        self.scenario_seed = None
        self.result_snapshot = None
        self.summary_window = None

        self.algorithm = tk.StringVar(value='MARL Dynamic 20')
        self.planner = tk.StringVar(value=DEFAULT_PLANNER)
        self.scenario = tk.StringVar(value=DEFAULT_SCENARIO)
        self.show_routes = tk.BooleanVar(value=True)
        self.cell = CELL
        self.seed = tk.StringVar(value='100')
        self.speed = tk.IntVar(value=100)
        self.metrics = {}
        self.robot_labels = {}

        self.build_ui()
        self.reset()
        self.root.protocol('WM_DELETE_WINDOW', self.close)

    def section_label(self, parent, title):
        tk.Label(
            parent, text=title, bg='white', fg='#334155',
            font=('Segoe UI', 9, 'bold'),
        ).pack(anchor='w')

    def build_ui(self):
        tk.Label(
            self.root, text='AI-Powered Multi-Robot Coordination',
            font=('Segoe UI', 20, 'bold'),
            bg=COLORS['background'], fg='#0f172a',
        ).pack(pady=(12, 2))
        self.scenario_label = tk.Label(
            self.root,
            font=('Segoe UI', 10),
            bg=COLORS['background'], fg='#475569',
        )
        self.scenario_label.pack(pady=(0, 12))

        # Main area: 20x20 grid left, controls + live metrics right.
        body = tk.Frame(self.root, bg=COLORS['background'])
        body.pack(fill='x', padx=15)

        self.canvas = tk.Canvas(
            body, width=GRID * CELL, height=GRID * CELL,
            bg='white', highlightthickness=0,
        )
        self.canvas.pack(side='left', anchor='n', padx=(0, 15))

        panel_container = tk.Frame(body, bg='white', width=420, height=600)
        panel_container.pack(side='left', fill='both', expand=True)
        panel_container.pack_propagate(False)

        panel_canvas = tk.Canvas(
            panel_container, bg='white', highlightthickness=0,
        )
        scrollbar = ttk.Scrollbar(
            panel_container, orient='vertical', command=panel_canvas.yview,
        )
        panel_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        panel_canvas.pack(side='left', fill='both', expand=True)

        panel = tk.Frame(panel_canvas, bg='white', padx=18, pady=15)
        window_id = panel_canvas.create_window((0, 0), window=panel, anchor='nw')
        panel.bind('<Configure>', lambda e: panel_canvas.configure(
            scrollregion=panel_canvas.bbox('all')
        ))
        panel_canvas.bind('<Configure>', lambda e: panel_canvas.itemconfigure(
            window_id, width=e.width
        ))

        self.section_label(panel, 'PATH PLANNER')
        self.planner_combo = ttk.Combobox(
            panel, textvariable=self.planner, values=list(PLANNERS), state='readonly',
        )
        self.planner_combo.pack(fill='x', pady=(4, 6))
        self.planner_combo.bind('<<ComboboxSelected>>', self.select_planner)
        self.planner_note = tk.Label(panel, bg='white', fg='#475569', wraplength=315,
                                     justify='left', anchor='w')
        self.planner_note.pack(fill='x', pady=(0, 8))
        self.section_label(panel, 'TASK ALLOCATION')
        self.algo_combo = ttk.Combobox(
            panel, textvariable=self.algorithm,
            values=list(ALGORITHMS), state='readonly',
        )
        self.algo_combo.pack(fill='x', pady=(4, 14))
        self.algo_combo.bind('<<ComboboxSelected>>', lambda _: self.reset())
        self.section_label(panel, 'WAREHOUSE SIZE')
        self.scenario_combo = ttk.Combobox(
            panel, textvariable=self.scenario, values=list(SCENARIOS), state='readonly',
        )
        self.scenario_combo.pack(fill='x', pady=(4, 8))
        self.scenario_combo.bind('<<ComboboxSelected>>', lambda _: self.reset())
        ttk.Checkbutton(panel, text='Show tentative routes', variable=self.show_routes,
                        command=self.draw).pack(anchor='w', pady=(0, 8))

        self.section_label(panel, 'SCENARIO SEED')
        ttk.Entry(panel, textvariable=self.seed).pack(
            fill='x', pady=(4, 12)
        )

        buttons = tk.Frame(panel, bg='white')
        buttons.pack(fill='x', pady=(0, 12))
        for text, command in (
            ('Start', self.start),
            ('Pause', self.pause),
            ('Step', self.single_step),
        ):
            ttk.Button(buttons, text=text, command=command).pack(
                side='left', fill='x', expand=True, padx=2
            )

        ttk.Button(
            panel, text='Reset Simulation', command=self.reset,
        ).pack(fill='x', pady=(0, 8))

        ttk.Button(
            panel, text='Saved Allocator Benchmarks',
            command=self.open_algorithm_comparison,
        ).pack(fill='x', pady=(0, 8))

        self.summary_button = ttk.Button(
            panel, text='View Simulation Summary',
            command=self.show_summary, state='disabled',
        )
        self.summary_button.pack(fill='x', pady=(0, 8))

        self.export_button = ttk.Button(
            panel, text='Export Results to CSV',
            command=self.export_results, state='disabled',
        )
        self.export_button.pack(fill='x', pady=(0, 15))

        self.section_label(panel, 'SPEED (DELAY IN MS)')
        ttk.Scale(panel, from_=20, to=500, variable=self.speed).pack(
            fill='x', pady=(4, 15)
        )

        self.section_label(panel, 'LIVE METRICS')
        metric_items = (
            ('step', 'Simulation step'),
            ('completed', 'Completed deliveries'),
            ('urgent', 'Urgent deliveries'),
            ('normal', 'Normal deliveries'),
            ('pending', 'Pending deliveries'),
            ('preemptions', 'Pickup preemptions'),
            ('distance', 'Total distance'),
            ('collisions', 'Collisions'),
            ('astar', 'Tracked A* calls'),
            ('reused', 'Reused ticks'),
            ('recoveries', 'Cycle recoveries'),
            ('corridor_admissions', 'Corridor admissions'),
            ('corridor_interventions', 'Corridor move overrides'),
            ('goal_rotations', 'Goal rotations'),
            ('yield', 'Yield events'),
        )
        for key, label in metric_items:
            line = tk.Frame(panel, bg='white')
            line.pack(fill='x', pady=5)
            tk.Label(
                line, text=label, bg='white', fg='#475569',
                font=('Segoe UI', 10),
            ).pack(side='left')
            value = tk.Label(
                line, text='0', bg='white', fg='#0f172a',
                font=('Segoe UI', 10, 'bold'),
            )
            value.pack(side='right')
            self.metrics[key] = value

        self.status = tk.Label(
            panel, text='Ready', bg='white', fg='#2563eb',
            font=('Segoe UI', 10, 'bold'), wraplength=340,
        )
        self.status.pack(pady=(20, 10))

        # NEW: Robot status cards are OUTSIDE the scrollable right panel.
        # They remain visible below the map, even if the panel scrolls.
        status_area = tk.Frame(self.root, bg=COLORS['background'])
        status_area.pack(fill='x', padx=15, pady=(10, 2))
        tk.Label(
            status_area, text='ROBOT STATUS',
            bg=COLORS['background'], fg='#334155',
            font=('Segoe UI', 10, 'bold'),
        ).pack(anchor='w', pady=(0, 6))

        cards = tk.Frame(status_area, bg=COLORS['background'])
        cards.pack(fill='x')
        self.cards = cards
        self.build_robot_cards(5)

        legend = tk.Frame(self.root, bg=COLORS['background'])
        legend.pack(fill='x', padx=16, pady=(9, 8))
        for color, name in (
            (COLORS['robots'][0], 'Robot'),
            (COLORS['shelf'], 'Shelf'),
            (COLORS['dynamic'], 'Moving obstacle'),
            (COLORS['normal'], 'Normal pickup'),
            (COLORS['urgent'], 'Urgent pickup'),
            (COLORS['delivery'], 'Delivery'),
        ):
            tk.Label(
                legend, text=f'● {name}    ', fg=color,
                bg=COLORS['background'],
                font=('Segoe UI', 9, 'bold'),
            ).pack(side='left')

    def build_robot_cards(self, count):
        cards = self.cards
        for widget in cards.winfo_children():
            widget.destroy()
        self.robot_labels.clear()
        for index in range(count):
            rid = index + 1
            card = tk.Frame(
                cards, bg='white', bd=1, relief='solid',
                padx=8, pady=6,
            )
            card.grid(row=index // 5, column=index % 5, padx=4, pady=2, sticky='nsew')
            cards.grid_columnconfigure(index % 5, weight=1, uniform='robot')

            tk.Label(
                card, text=f'● Robot {rid}',
                fg=COLORS['robots'][index], bg='white',
                font=('Segoe UI', 10, 'bold'), anchor='w',
            ).pack(fill='x')
            label = tk.Label(
                card, text='Idle\nNo task\nPosition: —\nDistance: 0 | Done: 0',
                bg='white', fg='#334155',
                font=('Segoe UI', 8), anchor='w', justify='left',
            )
            label.pack(fill='x', pady=(4, 0))
            self.robot_labels[rid] = label

    def select_planner(self, _event):
        if self.planner.get() != DEFAULT_PLANNER:
            self.algorithm.set('Hungarian V4')
        self.reset()

    def lock_configuration(self, locked):
        state = 'disabled' if locked else 'readonly'
        self.planner_combo.configure(state=state)
        self.scenario_combo.configure(state=state)
        self.algo_combo.configure(state=state if self.planner.get() == DEFAULT_PLANNER
                                  else 'disabled')

    def cancel_animation(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def reset(self):
        self.running = False
        self.finished = False
        self.cancel_animation()
        try:
            seed = int(self.seed.get())
            planner = self.planner.get()
            scenario = self.scenario.get()
            algorithm = self.algorithm.get()
            new_sim, new_generator = create_scenario(seed, planner, scenario, ALGORITHMS[algorithm])
            self.sim, self.generator = new_sim, new_generator
            self.active_configuration = (planner, scenario, algorithm)
            self.cell = GRID * CELL / self.sim.environment.cols
            self.scenario_label.configure(text=f'{scenario}  |  Seed {seed}')
            self.planner_note.configure(text=PLANNERS[planner][1])
            self.build_robot_cards(len(self.sim.robots))
            self.scenario_seed = seed
            self.result_snapshot = None
            self.summary_button.configure(state='disabled')
            self.export_button.configure(state='disabled')
            if self.summary_window is not None and self.summary_window.winfo_exists():
                self.summary_window.destroy()
            self.summary_window = None
            self.lock_configuration(False)
            self.status.config(text='Ready to start', fg='#2563eb')
            self.draw()
        except Exception as exc:
            self.sim = self.generator = None
            self.result_snapshot = None
            self.summary_button.configure(state='disabled')
            self.export_button.configure(state='disabled')
            self.lock_configuration(False)
            self.status.config(text='Scenario could not be loaded', fg='#dc2626')
            self.draw()
            messagebox.showerror('Reset error', str(exc))

    def open_algorithm_comparison(self):
        # A separate window reads the previously saved benchmark CSV.
        # The running simulation is not modified.
        try:
            from algorithm_comparison import open_comparison
            open_comparison(self.root)
        except Exception as exc:
            messagebox.showerror('Algorithm Comparison', str(exc), parent=self.root)

    def start(self):
        if self.running or self.finished or self.sim is None:
            return
        self.running = True
        self.lock_configuration(True)
        self.status.config(text='Simulation running', fg='#059669')
        self.animate()

    def pause(self):
        self.running = False
        self.cancel_animation()
        if not self.finished:
            self.status.config(text='Simulation paused', fg='#d97706')

    def single_step(self):
        if self.running or self.finished or self.sim is None:
            return
        self.lock_configuration(True)
        self.advance()

    def animate(self):
        self.after_id = None
        if not self.running:
            return
        self.advance()
        if self.running:
            self.after_id = self.root.after(
                max(20, int(self.speed.get())), self.animate
            )

    def advance(self):
        try:
            planner, _, algorithm = self.active_configuration
            if planner == DEFAULT_PLANNER:
                previous_allocator = simulation.allocate_tasks
                try:
                    simulation.allocate_tasks = ALGORITHMS[algorithm]
                    self.sim.step()
                finally:
                    simulation.allocate_tasks = previous_allocator
            else:
                self.sim.step()
            if self.sim.time_step <= 50:
                self.generator.update()
            self.draw()

            completed = sum(t.status == 'completed' for t in self.sim.tasks)
            done = (
                self.sim.time_step >= 50
                and len(self.sim.tasks) == 40
                and completed == 40
            )
            if done or self.sim.time_step >= MAX_STEPS:
                self.running = False
                self.finished = True
                self.cancel_animation()
                self.result_snapshot = self.build_result_snapshot(done)
                self.summary_button.configure(state='normal')
                self.export_button.configure(state='normal')
                if done:
                    self.status.config(
                        text='All 40 deliveries completed!', fg='#059669'
                    )
                else:
                    self.status.config(
                        text='Maximum steps reached', fg='#dc2626'
                    )
                self.show_summary()
        except Exception as exc:
            self.running = False
            self.cancel_animation()
            self.status.config(text='Simulation error', fg='#dc2626')
            messagebox.showerror('Simulation error', str(exc))

    def draw_circle(self, row, col, color, radius):
        cx = col * self.cell + self.cell / 2
        cy = row * self.cell + self.cell / 2
        self.canvas.create_oval(
            cx - radius, cy - radius, cx + radius, cy + radius,
            fill=color, outline='',
        )

    def draw(self):
        self.canvas.delete('all')
        if self.sim is None:
            return
        cell = self.cell
        for row in range(self.sim.environment.rows):
            for col in range(self.sim.environment.cols):
                x1, y1 = col * cell, row * cell
                color = (
                    COLORS['shelf']
                    if self.sim.environment.grid[row][col] != 0
                    else COLORS['floor']
                )
                self.canvas.create_rectangle(
                    x1, y1, x1 + cell, y1 + cell,
                    fill=color, outline='#cbd5e1',
                )

        for row, col in self.sim.environment.dynamic_obstacles:
            self.draw_circle(row, col, COLORS['dynamic'], 7)

        for task in self.sim.tasks:
            if task.status == 'completed':
                continue
            if task.status == 'picked_up':
                row, col = task.delivery
                color = COLORS['delivery']
            else:
                row, col = task.pickup
                color = COLORS['urgent'] if task.priority >= 3 else COLORS['normal']
            self.draw_circle(row, col, color, 5)

        cached_moves = getattr(self.sim, '_moves', ())
        for index, robot in enumerate(self.sim.robots):
            if not self.show_routes.get():
                continue
            path = robot.path or [move[robot.robot_id] for move in cached_moves]
            if not path:
                continue
            coords = []
            for row, col in [robot.position, *path]:
                coords.extend((col * cell + cell / 2, row * cell + cell / 2))
            if len(coords) >= 4:
                self.canvas.create_line(
                    *coords,
                    fill=COLORS['robots'][index % len(COLORS['robots'])],
                    width=3, dash=(5, 3), smooth=False,
                )

        for index, robot in enumerate(self.sim.robots):
            row, col = robot.position
            self.draw_circle(
                row, col, COLORS['robots'][index % len(COLORS['robots'])], 11
            )
            self.canvas.create_text(
                col * cell + cell / 2,
                row * cell + cell / 2,
                text=str(robot.robot_id), fill='white',
                font=('Segoe UI', 9, 'bold'),
            )

        self.update_metrics()
        self.update_robot_status()

    def update_metrics(self):
        tasks = self.sim.tasks
        completed = sum(t.status == 'completed' for t in tasks)
        urgent = [t for t in tasks if t.priority >= 3]
        urgent_completed = sum(t.status == 'completed' for t in urgent)
        values = {
            'step': self.sim.time_step,
            'completed': f'{completed}/{len(tasks)}',
            'urgent': f'{urgent_completed}/{len(urgent)}',
            'normal': f'{completed - urgent_completed}/{len(tasks) - len(urgent)}',
            'pending': sum(t.status == 'pending' for t in tasks),
            'preemptions': sum(getattr(t, 'preemption_count', 0) for t in tasks),
            'distance': self.sim.total_distance,
            'collisions': self.sim.collision_count,
            'astar': getattr(self.sim, 'cooperative_plans', self.sim.astar_calls)
                     + getattr(self.sim, 'escape_searches', 0),
            'reused': getattr(self.sim, 'reused_ticks', '—'),
            'recoveries': getattr(self.sim, 'livelock_recoveries', '—'),
            'corridor_admissions': getattr(self.sim, 'corridor_admissions', '—'),
            'corridor_interventions': getattr(self.sim, 'corridor_interventions', '—'),
            'goal_rotations': getattr(self.sim, 'goal_rotations', '—'),
            'yield': self.sim.yield_events,
        }
        for key, value in values.items():
            self.metrics[key].config(text=str(value))

    def update_robot_status(self):
        for robot in self.sim.robots:
            rid = robot.robot_id
            if robot.current_task is None:
                status = 'Idle'
                task_info = 'No task'
                goal = '—'
            else:
                task = robot.current_task
                status = 'Delivering' if robot.carrying_package else 'To pickup'
                task_info = f'Task {task.task_id} (P{task.priority})'
                goal = str(robot.goal)

            self.robot_labels[rid].config(text=(
                f'{status}\n'
                f'{task_info}\n'
                f'Pos: {robot.position} | Goal: {goal}\n'
                f'Dist: {self.sim.robot_distance[rid]} | '
                f'Wait: {self.sim.robot_waiting[rid]} | '
                f'Done: {robot.completed_tasks}'
            ))

    # ---------------------------------------
    # FINISHED SIMULATION: SUMMARY AND CSV
    # ---------------------------------------

    def build_result_snapshot(self, success):
        """Freeze results before a future Reset changes the simulation."""
        tasks = list(self.sim.tasks)
        completed = [t for t in tasks if t.status == 'completed']
        normal = [t for t in tasks if t.priority < 3]
        urgent = [t for t in tasks if t.priority >= 3]

        def group_average(group):
            durations = [
                t.completed_step - t.created_step
                for t in group
                if t.status == 'completed'
                and getattr(t, 'completed_step', None) is not None
                and getattr(t, 'created_step', None) is not None
            ]
            return round(sum(durations) / len(durations), 3) if durations else None

        summary = {
            'algorithm': self.active_configuration[2],
            'planner': self.active_configuration[0],
            'warehouse': self.active_configuration[1],
            'seed': self.scenario_seed,
            'success': bool(success),
            'simulation_steps': self.sim.time_step,
            'completed_tasks': len(completed),
            'total_tasks': len(tasks),
            'normal_completed': sum(t.status == 'completed' for t in normal),
            'normal_total': len(normal),
            'normal_avg_steps': group_average(normal),
            'urgent_completed': sum(t.status == 'completed' for t in urgent),
            'urgent_total': len(urgent),
            'urgent_avg_steps': group_average(urgent),
            'pickup_preemptions': sum(getattr(t, 'preemption_count', 0) for t in tasks),
            'total_distance': self.sim.total_distance,
            'collisions': self.sim.collision_count,
            'astar_calls': self.sim.astar_calls,
            'space_time_calls': getattr(self.sim, 'cooperative_plans', None),
            'escape_searches': getattr(self.sim, 'escape_searches', None),
            'reused_ticks': getattr(self.sim, 'reused_ticks', None),
            'cycle_recoveries': getattr(self.sim, 'livelock_recoveries', None),
            'corridor_admissions': getattr(self.sim, 'corridor_admissions', None),
            'corridor_interventions': getattr(self.sim, 'corridor_interventions', None),
            'goal_rotations': getattr(self.sim, 'goal_rotations', None),
            'replanning_events': self.sim.replanning_events,
            'yield_events': self.sim.yield_events,
            'yield_moves': self.sim.yield_moves,
        }
        task_rows = []
        for task in sorted(tasks, key=lambda t: t.task_id):
            created = getattr(task, 'created_step', None)
            finished = getattr(task, 'completed_step', None)
            duration = (
                finished - created
                if task.status == 'completed'
                and created is not None and finished is not None
                else None
            )
            task_rows.append({
                'task_id': task.task_id,
                'priority': task.priority,
                'status': task.status,
                'created_step': created,
                'completed_step': finished,
                'duration_steps': duration,
                'pickup': str(task.pickup),
                'delivery': str(task.delivery),
            })
        return {'summary': summary, 'tasks': task_rows}

    def show_summary(self):
        if self.result_snapshot is None:
            messagebox.showinfo(
                'Simulation Summary',
                'Finish the simulation before viewing the summary.',
                parent=self.root,
            )
            return

        if self.summary_window is not None and self.summary_window.winfo_exists():
            self.summary_window.lift()
            self.summary_window.focus_force()
            return

        result = self.result_snapshot['summary']
        window = tk.Toplevel(self.root)
        self.summary_window = window
        window.title('Simulation Summary')
        window.geometry('620x690')
        window.minsize(570, 650)
        window.configure(bg='#e2e8f0')
        window.transient(self.root)

        content = tk.Frame(window, bg='white', padx=23, pady=20)
        content.pack(fill='both', expand=True, padx=16, pady=16)
        tk.Label(
            content, text='Simulation Summary', bg='white',
            fg='#0f172a', font=('Segoe UI', 17, 'bold'),
        ).pack(anchor='w', pady=(0, 5))
        tk.Label(
            content,
            text='Completed successfully' if result['success']
            else 'Stopped at maximum simulation steps',
            bg='white', fg='#059669' if result['success'] else '#dc2626',
            font=('Segoe UI', 10, 'bold'),
        ).pack(anchor='w', pady=(0, 14))

        def fmt(value):
            return 'N/A' if value is None else str(value)

        rows = [
            ('Path planner', result['planner']),
            ('Task allocation', result['algorithm']),
            ('Scenario seed', result['seed']),
            ('Completed deliveries', f"{result['completed_tasks']}/{result['total_tasks']}"),
            ('Simulation steps', result['simulation_steps']),
            ('Total distance', result['total_distance']),
            ('Collisions', result['collisions']),
            ('Normal deliveries', f"{result['normal_completed']}/{result['normal_total']}"),
            ('Average normal delivery (steps)', fmt(result['normal_avg_steps'])),
            ('Urgent deliveries', f"{result['urgent_completed']}/{result['urgent_total']}"),
            ('Average urgent delivery (steps)', fmt(result['urgent_avg_steps'])),
            ('Spatial A* calls', result['astar_calls'] if result['space_time_calls'] is None
             else fmt(result['escape_searches'])),
            ('Space-time A* calls', fmt(result['space_time_calls'])),
            ('Reused ticks', fmt(result['reused_ticks'])),
            ('Cycle recoveries', fmt(result['cycle_recoveries'])),
        ]
        if result['corridor_admissions'] is not None:
            rows.extend((
                ('Corridor admissions', result['corridor_admissions']),
                ('Corridor move overrides', result['corridor_interventions']),
                ('Goal rotations', result['goal_rotations']),
            ))
        for label, value in rows:
            line = tk.Frame(content, bg='white')
            line.pack(fill='x', pady=5)
            tk.Label(
                line, text=label, bg='white', fg='#475569',
                font=('Segoe UI', 9), anchor='w',
            ).pack(side='left')
            tk.Label(
                line, text=str(value), bg='white', fg='#0f172a',
                font=('Segoe UI', 9, 'bold'), anchor='e',
            ).pack(side='right')

        button_bar = tk.Frame(content, bg='white')
        button_bar.pack(fill='x', pady=(15, 0))
        ttk.Button(
            button_bar, text='Export Results to CSV',
            command=self.export_results,
        ).pack(side='left', expand=True, fill='x', padx=(0, 5))
        ttk.Button(
            button_bar, text='Close', command=window.destroy,
        ).pack(side='left', expand=True, fill='x', padx=(5, 0))

    def export_results(self):
        if self.result_snapshot is None:
            messagebox.showinfo(
                'Export Results', 'Finish the simulation before exporting.',
                parent=self.root,
            )
            return

        results_folder = ROOT / 'results'
        results_folder.mkdir(parents=True, exist_ok=True)
        summary = self.result_snapshot['summary']
        algorithm = ''.join(
            c.lower() if c.isalnum() else '_'
            for c in summary['algorithm']
        ).strip('_')
        suggested = f"simulation_{algorithm}_seed_{summary['seed']}.csv"
        selected = filedialog.asksaveasfilename(
            parent=self.summary_window
            if self.summary_window is not None and self.summary_window.winfo_exists()
            else self.root,
            title='Save simulation results as CSV',
            initialdir=str(results_folder),
            initialfile=suggested,
            defaultextension='.csv',
            filetypes=[('CSV files', '*.csv')],
        )
        if not selected:
            return

        path = Path(selected)
        details_path = path.with_name(path.stem + '_tasks.csv')
        if details_path.exists():
            overwrite = messagebox.askyesno(
                'Overwrite task details?',
                f'The file {details_path.name} already exists. Replace it?',
                parent=self.root,
            )
            if not overwrite:
                return

        try:
            with path.open('w', newline='', encoding='utf-8-sig') as file:
                writer = csv.DictWriter(file, fieldnames=list(summary))
                writer.writeheader()
                writer.writerow(summary)

            task_rows = self.result_snapshot['tasks']
            if task_rows:
                with details_path.open('w', newline='', encoding='utf-8-sig') as file:
                    writer = csv.DictWriter(file, fieldnames=list(task_rows[0]))
                    writer.writeheader()
                    writer.writerows(task_rows)

        except OSError as exc:
            messagebox.showerror('CSV Export Error', str(exc), parent=self.root)
            return

        messagebox.showinfo(
            'Export successful',
            f'Summary saved to:\n{path}\n\nTask details saved to:\n{details_path}',
            parent=self.root,
        )

    def close(self):
        self.running = False
        self.cancel_animation()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    WarehouseGUI(root)
    root.mainloop()
