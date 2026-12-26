"""Command-line entry points for bounded Goal 03 experiments and observation UI."""

from __future__ import annotations

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk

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
    feed = tk.Listbox(frame, height=13, font=("Consolas", 10))
    feed.pack(fill="both", expand=True, pady=(10, 0))
    status = ttk.Label(root, text="Step 0")
    status.pack(anchor="w", padx=16, pady=(0, 12))
    cursor = {"value": 0, "step": 0}

    def render() -> None:
        canvas.delete("all")
        agent_locations: dict[str, str] = {}
        visible = events[: cursor["value"]]
        for event in visible:
            if event["type"] == "action":
                agent_locations[event["agent"]] = event["location"]
        xs = [160 + i * 180 for i in range(max(2, int(result["agents"])))]
        for i, x in enumerate(xs):
            canvas.create_oval(x - 28, 85, x + 28, 141, outline="#8191a8", width=2)
            canvas.create_text(x, 113, text=f"N{i}", fill="white", font=("Segoe UI", 11, "bold"))
            canvas.create_text(
                x, 165, text=agent_locations.get(f"agent-{i}", f"node-{i}"), fill="#b9c8dc"
            )
        canvas.create_text(
            22, 24, anchor="w", text=f"Resource · {result['resource_location']}", fill="#73e0ad"
        )
        feed.delete(0, tk.END)
        for item in visible[-80:]:
            summary = json.dumps(item, ensure_ascii=False, sort_keys=True)
            feed.insert(tk.END, summary)
        status.config(
            text=(
                f"Step {cursor['step']} · {cursor['value']} events · "
                f"{result['message_count']} messages"
            )
        )

    def advance() -> bool:
        if cursor["value"] < len(events):
            cursor["step"] = int(events[cursor["value"]]["step"])
            cursor["value"] += 1
            render()
            return True
        return False

    controls = ttk.Frame(root)
    controls.pack(anchor="w", padx=16, pady=(0, 12))
    ttk.Button(controls, text="Advance one event", command=advance).pack(side="left")
    ttk.Button(controls, text="Play recorded run", command=lambda: _play(root, advance)).pack(
        side="left", padx=8
    )
    render()
    root.mainloop()


def _play(root: tk.Tk, advance: object) -> None:
    callback = advance
    if callable(callback) and callback():
        root.after(700, lambda: _play(root, callback))


if __name__ == "__main__":
    main()
