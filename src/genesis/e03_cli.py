"""Command-line entry points for bounded Goal 03 experiments and observation UI."""

from __future__ import annotations

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

from genesis.experiments_goal03 import run_e03a, run_e03b


def main() -> None:
    parser = argparse.ArgumentParser(prog="genesis-e03")
    commands = parser.add_subparsers(dest="command", required=True)
    e03a = commands.add_parser("e03a", help="run continual-learning comparison")
    e03a.add_argument("--seed", type=int, default=17)
    e03a.add_argument("--phases", type=int, default=4)
    e03a.add_argument("--facts-per-phase", type=int, default=8)
    e03a.add_argument("--updates-per-phase", type=int, default=80)
    e03b = commands.add_parser("e03b", help="run collective-knowledge intervention")
    e03b.add_argument("--seed", type=int, default=29)
    e03b.add_argument("--agents", type=int, default=4)
    e03b.add_argument(
        "--condition", choices=("silent", "random", "useful", "oracle"), default="useful"
    )
    e03b.add_argument("--steps", type=int, default=4)
    e03b.add_argument("--persist", type=Path)
    viewer = commands.add_parser("view", help="inspect a persisted E03B result")
    viewer.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.command == "e03a":
        result = run_e03a(args.seed, args.phases, args.facts_per_phase, args.updates_per_phase)
    elif args.command == "e03b":
        result = run_e03b(args.seed, args.agents, args.condition, args.steps, args.persist)
    else:
        _view(args.result)
        return
    print(json.dumps(result, indent=2, sort_keys=True))


def _view(path: Path) -> None:
    """Render recorded events; this interface never changes simulation state."""
    document = json.loads(path.read_text(encoding="utf-8"))
    result = document.get("result", document)
    events = result["events"]
    root = tk.Tk()
    root.title("GENESIS | E03B research viewer")
    root.geometry("920x640")
    title = ttk.Label(
        root,
        text=f"Genesis World · {result['condition']} communication",
        font=("Segoe UI", 16, "bold"),
    )
    title.pack(anchor="w", padx=16, pady=(14, 4))
    ttk.Label(root, text="Recorded simulation events · observation only").pack(anchor="w", padx=16)
    frame = ttk.Frame(root)
    frame.pack(fill="both", expand=True, padx=16, pady=12)
    canvas = tk.Canvas(frame, bg="#101827", height=260, highlightthickness=0)
    canvas.pack(fill="x")
    inspection = ttk.Panedwindow(frame, orient="horizontal")
    inspection.pack(fill="both", expand=True, pady=(10, 0))
    event_panel = ttk.Frame(inspection)
    profile_panel = ttk.Frame(inspection)
    inspection.add(event_panel, weight=3)
    inspection.add(profile_panel, weight=2)
    feed = tk.Listbox(event_panel, height=12, font=("Consolas", 9))
    feed.pack(fill="both", expand=True)
    ttk.Label(profile_panel, text="Individual profile").pack(anchor="w")
    agent_ids = [f"agent-{index}" for index in range(int(result["agents"]))]
    selected_agent = tk.StringVar(value=agent_ids[0])
    chooser = ttk.Combobox(
        profile_panel, textvariable=selected_agent, values=agent_ids, state="readonly", width=15
    )
    chooser.pack(anchor="w", pady=(3, 6))
    detail = tk.Text(profile_panel, height=11, width=34, state="disabled", font=("Consolas", 9))
    detail.pack(fill="both", expand=True)
    status = ttk.Label(root, text="Step 0")
    status.pack(anchor="w", padx=16, pady=(0, 12))
    cursor: dict[str, Any] = {"value": 0, "step": 0, "playing": False}

    def render() -> None:
        canvas.delete("all")
        agent_locations = {agent_id: f"node-{index}" for index, agent_id in enumerate(agent_ids)}
        agent_energy = {agent_id: 10 for agent_id in agent_ids}
        visible_memories: dict[str, list[dict[str, Any]]] = {agent_id: [] for agent_id in agent_ids}
        active_resource_location = str(
            result.get("initial_resource_location", result["resource_location"])
        )
        visible = events[: cursor["value"]]
        for event in visible:
            if event["type"] == "environment_changed":
                active_resource_location = str(event["location"])
            elif event["type"] == "action":
                agent_locations[event["agent"]] = event["location"]
                agent_energy[event["agent"]] = int(event["energy"])
            elif event["type"] == "observation":
                visible_memories[event["agent"]].append(event["payload"])
            elif event["type"] == "message":
                if event["sender"]:
                    agent_energy[event["sender"]] -= int(event.get("virtual_cost", 0))
                visible_memories[event["receiver"]].append(event["payload"])
        xs = [160 + i * 180 for i in range(max(2, int(result["agents"])))]
        for i, x in enumerate(xs):
            canvas.create_oval(x - 28, 85, x + 28, 141, outline="#8191a8", width=2)
            canvas.create_text(x, 113, text=f"N{i}", fill="white", font=("Segoe UI", 11, "bold"))
            canvas.create_text(
                x, 165, text=agent_locations.get(f"agent-{i}", f"node-{i}"), fill="#b9c8dc"
            )
        canvas.create_text(
            22, 24, anchor="w", text=f"Resource · {active_resource_location}", fill="#73e0ad"
        )
        feed.delete(0, tk.END)
        for item in visible[-80:]:
            summary = json.dumps(item, ensure_ascii=False, sort_keys=True)
            feed.insert(tk.END, summary)
        agent_id = selected_agent.get()
        history = [
            event
            for event in visible
            if agent_id in {event.get("agent"), event.get("sender"), event.get("receiver")}
        ]
        detail.configure(state="normal")
        detail.delete("1.0", tk.END)
        detail.insert(tk.END, f"ID: {agent_id}\nPosition: {agent_locations[agent_id]}\n")
        detail.insert(tk.END, f"Virtual energy: {agent_energy[agent_id]}\n\nMemories\n")
        for memory in visible_memories[agent_id]:
            detail.insert(
                tk.END, f"{memory.get('subject')} {memory.get('relation')} {memory.get('value')}\n"
            )
        detail.insert(tk.END, "\nRecent experiences\n")
        for event in history[-12:]:
            detail.insert(tk.END, json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        detail.configure(state="disabled")
        resource_capacity = int(result.get("resource_capacity_total", 0))
        collected_so_far = sum(
            event.get("action") == "collect" and event.get("success") is True for event in visible
        )
        messages_so_far = sum(event.get("type") == "message" for event in visible)
        status.config(
            text=(
                f"Step {cursor['step']} · {cursor['value']} events · "
                f"{messages_so_far} messages · "
                f"collected {collected_so_far}/{resource_capacity}"
            )
        )

    def advance() -> bool:
        if cursor["value"] < len(events):
            cursor["step"] = int(events[cursor["value"]]["step"])
            cursor["value"] += 1
            render()
            return True
        return False

    chooser.bind("<<ComboboxSelected>>", lambda _event: render())
    controls = ttk.Frame(root)
    controls.pack(anchor="w", padx=16, pady=(0, 12))
    ttk.Button(controls, text="Advance one event", command=advance).pack(side="left")
    speed = tk.StringVar(value="1x")
    ttk.Combobox(
        controls,
        textvariable=speed,
        values=("0.25x", "0.5x", "1x", "2x", "4x"),
        state="readonly",
        width=7,
    ).pack(side="left", padx=8)

    def play_next() -> None:
        if cursor["playing"] and advance():
            interval = {"0.25x": 2000, "0.5x": 1000, "1x": 700, "2x": 350, "4x": 175}[speed.get()]
            root.after(interval, play_next)
        else:
            cursor["playing"] = False

    def start() -> None:
        if not cursor["playing"]:
            cursor["playing"] = True
            play_next()

    def pause() -> None:
        cursor["playing"] = False

    ttk.Button(controls, text="Start", command=start).pack(side="left")
    ttk.Button(controls, text="Pause", command=pause).pack(side="left", padx=8)
    render()
    root.mainloop()


if __name__ == "__main__":
    main()
