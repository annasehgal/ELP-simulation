"""Dzanga dashboard with a rectangular park and optional paired FIFO trial."""
import tkinter as tk
from tkinter import ttk

import numpy as np

from queue_fifo import (
    DzangaApp, DzangaSimulation, Elephant, Mic, Poacher, Ranger, StepEvents,
    NUM_POACHERS, parse_args, m2px,
)


class BoxSimulation(DzangaSimulation):
    def _build_park_grid(self):
        # Close the rectangle for perimeter microphone placement.
        self.park_boundary_x = np.array([10., 590., 590., 10., 10.])
        self.park_boundary_y = np.array([70., 70., 530., 530., 70.])
        super()._build_park_grid()


class PairedTrial(BoxSimulation):
    def __init__(self, order, seed=0):
        super().__init__(1, 2, seed, 2)
        self.rangers = [Ranger(300, 170)]
        self.poachers = [Poacher(x, 170, x, 500) for x in (240, 360)]
        self.elephants = [Elephant(x, 170 + m2px(3600), x, 80) for x in (240, 360)]
        self.mics = [Mic(x, 170) for x in (240, 360)]
        if order == "BA":
            self.mics.reverse()
        self.rng.seed(seed)
        self.pending = 0.0
        self.assignments = {}

    def name(self, target):
        return next((k for k, p in zip("AB", self.poachers) if p is target), None)

    def step(self, real_dt, time_multiplier):
        # Keep scans and random draws reproducible across playback speeds.
        self.pending += real_dt * time_multiplier
        events = StepEvents()
        while self.pending >= 1 and self.caught_count < 2:
            self.pending -= 1
            tick = super().step(1, 1)
            events.poached_alert |= tick.poached_alert
            events.caught_alert |= tick.caught_alert
            key = self.name(self.rangers[0].target)
            if key:
                self.assignments.setdefault(key, int(self.current_sim_time))
        return events

    def report_text(self):
        return super().report_text().replace("STRATEGY: Uniform Spread", "Paired microphones")


class RangerApp(DzangaApp):
    background_file = "ranger_map.png"
    map_title = "Rectangular park"
    map_detail = "FIFO ranger response"

    def __init__(self, root, strategy, num_mics, seed=None):
        self.mode = tk.StringVar(root, value="Full box")
        super().__init__(root, strategy, num_mics, seed)
        root.title("Dzanga • Ranger response")
        self.full_counts = None
        self.mode.set("A → B")
        self.change_mode()

    def simulation_class(self, strategy, num_mics, seed=None, num_poachers=NUM_POACHERS):
        if self.mode.get() == "Full box":
            return BoxSimulation(strategy, num_mics, seed, num_poachers)
        # Seed 0 detects both pairs on scan one. All encounter
        # outcomes still come from the simulation's normal probability roll.
        return PairedTrial(self.mode.get().replace(" → ", ""), 0 if seed is None else seed)

    def _build_ui(self):
        super()._build_ui()
        bar = self.slider.master
        self.settings = [widget for widget in bar.grid_slaves(row=1)
                         if int(widget.grid_info()["column"]) in (3, 4, 5)]
        ttk.Label(bar, text="Scenario", background=self.BG, foreground="white").grid(row=2, column=0, sticky="w")
        mode = ttk.Combobox(bar, textvariable=self.mode, width=12, state="readonly",
                            values=("Full box", "A → B", "B → A"))
        mode.grid(row=2, column=0, sticky="e")
        mode.bind("<<ComboboxSelected>>", self.change_mode)
        self.note = tk.Label(bar, bg=self.BG, fg="white")
        self.note.grid(row=2, column=1, columnspan=6)

    def change_mode(self, event=None):
        paired = self.mode.get() != "Full box"
        if paired and self.full_counts is None:
            self.full_counts = self.mics_var.get(), self.poachers_var.get()
            self.mics_var.set("2")
            self.poachers_var.set("2")
        elif not paired and self.full_counts is not None:
            self.mics_var.set(self.full_counts[0])
            self.poachers_var.set(self.full_counts[1])
            self.full_counts = None
        for widget in self.settings:
            state = "readonly" if isinstance(widget, ttk.Combobox) else "normal"
            widget.configure(state="disabled" if paired else state)
        self.note.configure(text="2 mics · 2 poachers · 2 elephants · 1 ranger" if paired
                            else "Change settings above, then press Reset")
        self.reset_simulation()

    def reset_simulation(self):
        self.pause_button.configure(command=self.toggle_pause)
        self.status_until = 0
        super().reset_simulation()
        if isinstance(self.sim, PairedTrial):
            self.toggle_pause()

    def replay(self):
        self.reset_simulation()
        self.toggle_pause()


    def _draw_boundary(self):
        x, y = self.sim.park_boundary_x, self.sim.park_boundary_y
        self.canvas.create_rectangle(
            min(x), min(y), max(x), max(y),
            fill="#243e2c", outline="#ffe395", width=3, tags="static",
        )

    def _redraw_static(self):
        super()._redraw_static()
        self.dispatch = self.canvas.create_text(300, 16, fill="white", font=("Helvetica", 14))
        if isinstance(self.sim, PairedTrial):
            for key, p in zip("AB", self.sim.poachers):
                self.canvas.create_text(p.x, p.y-38, text=key, fill="white", font=("Helvetica", 16))
            self.canvas.create_text(15, 560, anchor="w", fill="white",
                                    text="Initial distance to each poacher: 9,480 m")
            self.outcome = self.canvas.create_text(15, 580, anchor="w", fill="#ffca55")

    def _render_dynamic(self):
        super()._render_dynamic()
        s = self.sim
        text = f"{s.current_sim_time:.0f} s    |    Waiting: {len(s.alert_queue)}"
        if isinstance(s, PairedTrial):
            assigned = "   ".join(f"{k} at {t} s" for k, t in s.assignments.items())
            waiting = ", ".join(s.name(p) for p in s.alert_queue)
            text = f"{s.current_sim_time:.0f} s    |    Assigned: {assigned or '—'}    |    Waiting: {waiting or '—'}"
            states = ["Poached" if e.is_poached else "Threatened" if e.is_threatened else "Safe"
                      for e in s.elephants]
            self.canvas.itemconfigure(self.outcome, text=f"Elephants     A: {states[0]}     B: {states[1]}")
            if s.caught_count == 2 and not self.paused:
                self.toggle_pause()
                self.pause_button.configure(text="REPLAY", command=self.replay)
            elif s.caught_count < 2:
                self.pause_button.configure(command=self.toggle_pause)
        self.canvas.itemconfigure(self.dispatch, text=text)
        # At 158 m per pixel, a 100 m encounter puts both markers on one pixel.
        self.canvas.delete("threat_ring")
        for e in s.elephants:
            if e.is_threatened and not e.is_poached:
                self.canvas.create_oval(e.x-10, e.y-10, e.x+10, e.y+10,
                                        outline="yellow", width=2, tags="threat_ring")


if __name__ == "__main__":
    args = parse_args()
    if args.headless:
        sim = BoxSimulation(args.strategy, args.mics, args.seed)
        for _ in range(args.steps):
            sim.step(1/60, 1000)
        print(sim.report_text())
    else:
        root = tk.Tk()
        RangerApp(root, args.strategy, args.mics, args.seed)
        root.mainloop()
