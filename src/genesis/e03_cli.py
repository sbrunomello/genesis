"""Command-line entry points for bounded Goal 03 experiments and observation UI."""

from __future__ import annotations

import argparse
import json
import math
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

from genesis.experiments_goal03 import run_e03a, run_e03b_legacy, run_e03b_world
from genesis.shared_world import SharedWorld, WorldConfig


def main() -> None:
    parser = argparse.ArgumentParser(prog="genesis-e03")
    commands = parser.add_subparsers(dest="command", required=True)
    e03a = commands.add_parser("e03a", help="run continual-learning comparison")
    e03a.add_argument("--seed", type=int, default=17)
    e03a.add_argument("--phases", type=int, default=4)
    e03a.add_argument("--facts-per-phase", type=int, default=8)
    e03a.add_argument("--updates-per-phase", type=int, default=80)
    e03a.add_argument("--replay-capacity", type=int, default=12)
    e03a.add_argument(
        "--rule", choices=("linear_shift", "scaled_shift", "xor_shift"), default="linear_shift"
    )
    e03b = commands.add_parser("e03b", help="run an integrated shared-world condition")
    e03b.add_argument("--seed", type=int, default=29)
    e03b.add_argument(
        "--condition",
        choices=(
            "learned_silent",
            "frozen_silent",
            "learned_autonomous",
            "frozen_autonomous",
            "predefined_reference",
            "content_truthful",
            "content_randomized",
            "oracle",
        ),
        default="learned_autonomous",
    )
    e03b.add_argument("--steps", type=int, default=24)
    legacy = commands.add_parser("e03b-legacy", help="reproduce the historical standalone E03B")
    legacy.add_argument("--seed", type=int, default=29)
    legacy.add_argument("--agents", type=int, default=4)
    legacy.add_argument(
        "--condition", choices=("silent", "random", "useful", "oracle"), default="useful"
    )
    legacy.add_argument("--steps", type=int, default=4)
    legacy.add_argument("--persist", type=Path)
    viewer = commands.add_parser("view", help="inspect a persisted E03B result")
    viewer.add_argument("result", type=Path)
    world = commands.add_parser("world", help="start and save a shared-world simulation")
    world.add_argument("--seed", type=int, default=29)
    world.add_argument("--agents", type=int, default=4)
    world.add_argument("--steps", type=int, default=10)
    world.add_argument("--output", type=Path, required=True)
    live = commands.add_parser("live", help="start a local interactive shared-world run")
    live.add_argument("--seed", type=int, default=29)
    live.add_argument("--agents", type=int, default=4)
    live.add_argument("--max-steps", type=int, default=100)
    live.add_argument("--snapshot", type=Path, default=Path("results/live-world.json"))
    resume = commands.add_parser("resume", help="resume a saved shared-world execution")
    resume.add_argument("snapshot", type=Path)
    resume.add_argument("--steps", type=int, default=10, help="additional steps to execute")
    resume.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "e03a":
        result = run_e03a(
            args.seed,
            args.phases,
            args.facts_per_phase,
            args.updates_per_phase,
            args.rule,
            args.replay_capacity,
        )
    elif args.command == "e03b":
        result = run_e03b_world(args.seed, args.condition, args.steps)
    elif args.command == "e03b-legacy":
        result = run_e03b_legacy(args.seed, args.agents, args.condition, args.steps, args.persist)
    elif args.command == "world":
        world_state = SharedWorld(
            WorldConfig(seed=args.seed, agent_ids=tuple(f"agent-{i}" for i in range(args.agents)))
        )
        if not 1 <= args.steps <= world_state.config.max_steps:
            parser.error("--steps must be within the configured world step limit")
        for _ in range(args.steps):
            world_state.step()
        artifact = world_state.save_snapshot(args.output)
        result = {
            "run_id": world_state.run_id,
            "seed": world_state.config.seed,
            "step_index": world_state.step_index,
            "event_count": len(world_state.events),
            "snapshot": str(artifact),
        }
    elif args.command == "resume":
        world_state = SharedWorld.load_snapshot(args.snapshot)
        if not 1 <= args.steps <= world_state.config.max_steps - world_state.step_index:
            parser.error("--steps exceeds the remaining configured world step limit")
        for _ in range(args.steps):
            world_state.step()
        artifact = world_state.save_snapshot(args.output)
        result = {
            "run_id": world_state.run_id,
            "seed": world_state.config.seed,
            "step_index": world_state.step_index,
            "event_count": len(world_state.events),
            "snapshot": str(artifact),
        }
    elif args.command == "live":
        live_world = SharedWorld(
            WorldConfig(
                seed=args.seed,
                agent_ids=tuple(f"agent-{i}" for i in range(args.agents)),
                max_steps=args.max_steps,
            )
        )
        _view_document(live_world.to_document(), live_world=live_world, snapshot_base=args.snapshot)
        return
    else:
        _view(args.result)
        return
    print(json.dumps(result, indent=2, sort_keys=True))


def _view(path: Path) -> None:
    """Render recorded events; this interface never changes simulation state."""
    document = json.loads(path.read_text(encoding="utf-8"))
    _view_document(document.get("result", document))


def _view_document(
    document: dict[str, Any],
    live_world: SharedWorld | None = None,
    snapshot_base: Path | None = None,
) -> None:
    """Render persisted events or advance a live world only through user controls."""
    result = _normalize_world_document(document)
    events = result["events"]
    root = tk.Tk()
    root.title("GENESIS | SharedWorld live" if live_world else "GENESIS | research viewer")
    root.geometry("920x640")
    title = ttk.Label(
        root,
        text=(
            f"Genesis World · {result['condition']} communication"
            if result["condition"] in {"silent", "random", "useful", "oracle"}
            else f"Genesis World · {result['condition']}"
        ),
        font=("Segoe UI", 16, "bold"),
    )
    title.pack(anchor="w", padx=16, pady=(14, 4))
    subtitle = (
        "Live simulation · controls advance the world"
        if live_world
        else "Recorded simulation events · observation only"
    )
    ttk.Label(root, text=subtitle).pack(anchor="w", padx=16)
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
    agent_ids = list(
        result.get("agent_ids", [f"agent-{index}" for index in range(int(result["agents"]))])
    )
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
        config = result.get("config", {})
        state = _reduce_world_events(
            events,
            cursor["value"],
            config,
            result.get("initial_agent_nodes", {}),
            result.get("initial_resource_location", result.get("resource_location", "node-0")),
            int(result.get("resource_capacity_total", 0)),
            learning_state_available=(
                int(result.get("event_schema_version", result.get("format_version", 0))) >= 4
            ),
        )
        agent_locations = state["agent_locations"]
        agent_energy = state["agent_energy"]
        visible_memories: dict[str, list[dict[str, Any]]] = {agent_id: [] for agent_id in agent_ids}
        visible = events[: cursor["value"]]
        for event in visible:
            if event["type"] == "observation":
                payloads = event.get("payload") or [
                    {
                        "subject": event.get("resource"),
                        "relation": "located_at",
                        "value": event.get("node", event.get("location")),
                    }
                ]
                if isinstance(payloads, dict):
                    payloads = [payloads]
                visible_memories[event["agent"]].extend(payloads)
            elif event["type"] == "message_received" and event.get("valid", True):
                visible_memories[event["receiver"]].append(event["payload"])
        node_ids = list(config.get("nodes", [f"node-{i}" for i in range(max(2, len(agent_ids)))]))
        canvas_width = max(600, canvas.winfo_width())
        center_x = canvas_width / 2
        center_y = 112
        radius_x = max(170, min(340, (canvas_width - 120) / 2))
        radius_y = 64
        node_positions = [
            (
                center_x + radius_x * math.cos(-math.pi / 2 + 2 * math.pi * i / len(node_ids)),
                center_y + radius_y * math.sin(-math.pi / 2 + 2 * math.pi * i / len(node_ids)),
            )
            for i in range(len(node_ids))
        ]
        for index, (x, y) in enumerate(node_positions):
            next_x, next_y = node_positions[(index + 1) % len(node_positions)]
            canvas.create_line(x, y, next_x, next_y, fill="#39475c", width=2)
        for i, (node, (x, y)) in enumerate(zip(node_ids, node_positions, strict=True)):
            canvas.create_oval(
                x - 28, y - 28, x + 28, y + 28, outline="#8191a8", fill="#1d293a", width=2
            )
            canvas.create_text(x, y, text=f"N{i}", fill="white", font=("Segoe UI", 11, "bold"))
            canvas.create_text(x, y + 39, text=node, fill="#b9c8dc")
            colocated_resources = [
                item
                for item in state["resources"].values()
                if item["node"] == node and item["units"] > 0
            ]
            for resource_index, _resource in enumerate(colocated_resources):
                marker_y = y - 27 + resource_index * 9
                canvas.create_oval(
                    x + 17, marker_y, x + 26, marker_y + 9, outline="#73e0ad", fill="#73e0ad"
                )
            colocated = [agent_id for agent_id in agent_ids if agent_locations[agent_id] == node]
            for agent_index, individual_id in enumerate(colocated):
                dot_x = x + (agent_index - (len(colocated) - 1) / 2) * 22
                dot_y = y + 59
                canvas.create_oval(
                    dot_x - 8, dot_y - 8, dot_x + 8, dot_y + 8, outline="#a9d8ff", fill="#4287b5"
                )
                canvas.create_text(
                    dot_x,
                    dot_y,
                    text=str(agent_ids.index(individual_id)),
                    fill="white",
                    font=("Segoe UI", 8, "bold"),
                )
        canvas.create_text(
            22,
            24,
            anchor="w",
            text="Resources · "
            + ", ".join(
                f"{key}@{item['node']}:{item['units']}" for key, item in state["resources"].items()
            ),
            fill="#73e0ad",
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
        if live_world is not None:
            q_entries = len(live_world.agents[agent_id].q_values)
            experience_count = len(live_world.agents[agent_id].experiences)
        else:
            q_entries = state["agent_q_entries"].get(agent_id, 0)
            experience_count = state["agent_experience_counts"].get(agent_id, 0)
        q_label = "not recorded in this snapshot format" if q_entries is None else str(q_entries)
        experience_label = (
            "not recorded in this snapshot format"
            if experience_count is None
            else str(experience_count)
        )
        detail.insert(
            tk.END,
            f"\nLearning state\nQ state-actions: {q_label}\n"
            f"Recorded experiences: {experience_label}\n",
        )
        inventory = state["agent_inventory"].get(agent_id, {})
        detail.insert(tk.END, f"Inventory: {inventory or 'empty'}\n")
        for memory in visible_memories[agent_id]:
            valid_until = memory.get("valid_until_step")
            current_validity = (
                "unknown"
                if valid_until is None
                else "active"
                if cursor["step"] <= int(valid_until)
                else "expired"
            )
            detail.insert(
                tk.END,
                f"{memory.get('subject')} {memory.get('relation')} {memory.get('value')}\n"
                f"  source={memory.get('source', 'legacy')} direct={memory.get('direct', False)} "
                f"sender={memory.get('source_agent')} observed={memory.get('observed_step')} "
                f"received={memory.get('received_step')} valid_until={valid_until} "
                f"status={current_validity}\n",
            )
        detail.insert(tk.END, "\nRecent experiences\n")
        for event in history[-12:]:
            detail.insert(tk.END, json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        detail.configure(state="disabled")
        resource_capacity = sum(item["capacity_total"] for item in state["resources"].values())
        resource_units = sum(item["units"] for item in state["resources"].values())
        collected_so_far = sum(
            event.get("action") == "collect" and event.get("success") is True for event in visible
        )
        messages_sent = sum(event.get("type") == "message_sent" for event in visible)
        messages_received = sum(event.get("type") == "message_received" for event in visible)
        status.config(
            text=(
                f"Step {cursor['step']} · {cursor['value']} events · "
                f"sent {messages_sent} · received {messages_received} · "
                f"resource {resource_units}/{resource_capacity} · collected {collected_so_far}"
            )
        )

    def advance() -> bool:
        if cursor["value"] < len(events):
            step = int(events[cursor["value"]]["step"])
            while cursor["value"] < len(events) and int(events[cursor["value"]]["step"]) == step:
                cursor["value"] += 1
            cursor["step"] = step
            render()
            return True
        if live_world is not None and live_world.step_index < live_world.config.max_steps:
            live_world.step()
            return advance()
        return False

    chooser.bind("<<ComboboxSelected>>", lambda _event: render())
    controls = ttk.Frame(root)
    controls.pack(anchor="w", padx=16, pady=(0, 12))
    ttk.Button(controls, text="Advance one step", command=advance).pack(side="left")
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

    def save_snapshot() -> None:
        if live_world is None or snapshot_base is None:
            return
        candidate = snapshot_base
        suffix = 1
        while (
            candidate.exists()
            or candidate.with_suffix(candidate.suffix + ".manifest.json").exists()
        ):
            candidate = snapshot_base.with_name(
                f"{snapshot_base.stem}-step-{live_world.step_index}-{suffix}{snapshot_base.suffix}"
            )
            suffix += 1
        try:
            live_world.save_snapshot(candidate)
        except OSError as error:
            status.config(text=f"Snapshot save failed · {error}")
        else:
            status.config(text=f"Snapshot saved · {candidate} · run {live_world.run_id}")

    if live_world is not None:
        ttk.Button(controls, text="Save snapshot", command=save_snapshot).pack(side="left", padx=8)
    render()
    root.mainloop()


def _normalize_world_document(document: dict[str, Any]) -> dict[str, Any]:
    """Adapt a checkpoint to the common replay-view fields without exposing future events."""
    if document.get("format_version") not in {2, 3, 4, 5} or "resource_state" not in document:
        return document
    config = document["config"]
    return {
        **document,
        "condition": "shared world · learned individual policies",
        "agents": len(config["agent_ids"]),
        "agent_ids": config["agent_ids"],
        "agent_q_entries": {
            agent_id: len(agent["policy"]["q_values"])
            for agent_id, agent in document["agents"].items()
        },
        "agent_experience_counts": {
            agent_id: len(agent["policy"]["experiences"])
            for agent_id, agent in document["agents"].items()
        },
        "initial_agent_nodes": document.get("initial_agent_nodes", {}),
        "initial_resource_location": config["resource_sites"][0][1],
        "resource_location": next(iter(document["resource_state"].values()))["node"],
        "resource_capacity_total": sum(site[2] for site in config["resource_sites"]),
    }


def _reduce_world_events(
    events: list[dict[str, Any]],
    count: int,
    config: dict[str, Any],
    initial_agent_nodes: dict[str, str],
    initial_resource_location: str,
    resource_capacity: int,
    learning_state_available: bool = True,
) -> dict[str, Any]:
    """Purely reduce an event prefix into the world state visible at that time."""
    agent_ids = list(config.get("agent_ids", initial_agent_nodes))
    locations = {
        agent: initial_agent_nodes.get(agent, f"node-{i}") for i, agent in enumerate(agent_ids)
    }
    energy = {agent: int(config.get("initial_energy", 10)) for agent in agent_ids}
    inventory: dict[str, dict[str, int]] = {agent: {} for agent in agent_ids}
    resource_sites = config.get("resource_sites", ())
    resources: dict[str, dict[str, int | str]] = {
        str(resource_id): {
            "node": str(node),
            "units": int(units),
            "capacity_total": int(units),
            "discarded": 0,
        }
        for resource_id, node, units in resource_sites
    }
    if not resources:
        resources["resource-0"] = {
            "node": initial_resource_location,
            "units": resource_capacity,
            "capacity_total": resource_capacity,
            "discarded": 0,
        }
    q_entries: dict[str, int | None] = {agent: 0 for agent in agent_ids}
    experience_counts: dict[str, int | None] = {agent: 0 for agent in agent_ids}
    if not learning_state_available:
        q_entries = {agent: None for agent in agent_ids}
        experience_counts = {agent: None for agent in agent_ids}
    messages_sent = 0
    messages_received = 0
    for event in events[:count]:
        if event.get("type") == "environment_changed":
            resource_id = str(event.get("resource", next(iter(resources))))
            item = resources.setdefault(
                resource_id,
                {
                    "node": str(event.get("previous_node", "")),
                    "units": 0,
                    "capacity_total": 0,
                    "discarded": 0,
                },
            )
            item["node"] = str(event.get("node", event.get("location", item["node"])))
            item["units"] = int(event.get("units", event.get("resource_units", item["units"])))
            item["capacity_total"] = int(item["capacity_total"]) + int(
                event.get("capacity_added", event.get("units", 0))
            )
            item["discarded"] = int(item["discarded"]) + int(event.get("discarded_units", 0))
        elif event.get("type") == "resource_regenerated":
            resource_id = str(event["resource"])
            item = resources[resource_id]
            item["units"] = int(event.get("remaining", int(item["units"]) + int(event["units"])))
            item["capacity_total"] = int(item["capacity_total"]) + int(
                event.get("capacity_added", event["units"])
            )
        elif event.get("type") in {"resource_collection_batch", "resource_collected"}:
            resource_id = str(event.get("resource", next(iter(resources))))
            if resource_id in resources:
                resources[resource_id]["units"] = int(
                    event.get("remaining", resources[resource_id]["units"])
                )
        elif event.get("type") == "resource_used":
            agent = str(event["agent"])
            resource_id = str(event["resource"])
            inventory[agent][resource_id] = max(
                0, inventory[agent].get(resource_id, 0) - int(event["units"])
            )
        elif event.get("type") == "action":
            agent = str(event.get("agent"))
            if agent in locations:
                locations[agent] = str(event.get("location", event.get("node", locations[agent])))
                if "energy" in event:
                    energy[agent] = max(0, int(event["energy"]))
                if event.get("action") == "collect" and event.get("success") is True:
                    resource_id = str(event["resource"])
                    inventory[agent][resource_id] = inventory[agent].get(resource_id, 0) + 1
        elif event.get("type") == "learning_update":
            agent = str(event["agent"])
            q_entries[agent] = int(event.get("q_entries", q_entries.get(agent) or 0))
            experience_counts[agent] = int(
                event.get("experience_count", experience_counts.get(agent) or 0)
            )
        elif event.get("type") == "message_sent":
            messages_sent += 1
        elif event.get("type") == "message_received":
            messages_received += 1
    first_resource = next(iter(resources.values()))
    return {
        "agent_locations": locations,
        "agent_energy": energy,
        "agent_inventory": inventory,
        "resources": resources,
        "resource_location": first_resource["node"],
        "resource_units": first_resource["units"],
        "agent_q_entries": q_entries,
        "agent_experience_counts": experience_counts,
        "messages_sent": messages_sent,
        "messages_received": messages_received,
    }


if __name__ == "__main__":
    main()
