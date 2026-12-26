"""Render reproducible Goal 03 summary figures as publication-ready SVG."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape


def _text(x: float, y: float, value: str, size: int = 16, anchor: str = "middle") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Arial, sans-serif" font-size="{size}" fill="#172033">'
        f"{escape(value)}</text>"
    )


def _render(summary: dict[str, object]) -> tuple[str, dict[str, object]]:
    e03a = summary["e03a"]
    e03b = summary["e03b"]
    assert isinstance(e03a, dict) and isinstance(e03b, dict)
    capacities = [6, 12, 24]
    conditions = [
        "learned_silent",
        "frozen_silent",
        "learned_autonomous",
        "frozen_autonomous",
        "predefined_reference",
        "content_truthful",
        "content_randomized",
        "oracle",
    ]
    width, height = 1400, 720
    seed_set = summary["preregistered_seed_set"]
    seed_label = f"{min(seed_set)}–{max(seed_set)}" if seed_set else "not specified"
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        _text(width / 2, 34, "GENESIS Goal 03 · hardening experiment summary", 24),
        _text(
            width / 2,
            60,
            (
                f"Independent seeds {seed_label} · mean and 95% t interval · "
                f"n={len(seed_set)} per condition"
            ),
            14,
        ),
    ]
    panels = [(75, 100, 565, 500), (760, 100, 565, 500)]
    colors = {"retention_accuracy": "#2563eb", "generalization_accuracy": "#dc2626"}
    for panel_index, (x0, y0, panel_width, panel_height) in enumerate(panels):
        left, top = x0 + 60, y0 + 54
        plot_width, plot_height = panel_width - 86, panel_height - 126
        bottom = top + plot_height
        for tick in range(0, 11, 2):
            value = tick / 10 if panel_index == 0 else tick * 0.7
            y = bottom - value / (1.0 if panel_index == 0 else 7.0) * plot_height
            parts.append(
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" '
                f'y2="{y:.1f}" stroke="#d8dee9" stroke-width="1"/>'
            )
            parts.append(_text(left - 12, y + 5, f"{value:.1f}", 12, "end"))
        parts.extend(
            [
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#334155"/>',
                (
                    f'<line x1="{left}" y1="{bottom}" x2="{left + plot_width}" '
                    f'y2="{bottom}" stroke="#334155"/>'
                ),
            ]
        )
        if panel_index == 0:
            parts.append(_text(x0 + panel_width / 2, y0 + 24, "E03A · replay capacity", 18))
            points: dict[str, list[tuple[float, float, float]]] = {key: [] for key in colors}
            for index, capacity in enumerate(capacities):
                group = e03a[str(capacity)]
                px = left + (index + 0.5) * plot_width / len(capacities)
                for key, color in colors.items():
                    stats = group[key]
                    mean = float(stats["mean"])
                    low_ci = float(stats.get("ci95_low", mean - float(stats["sample_sd"])))
                    high_ci = float(stats.get("ci95_high", mean + float(stats["sample_sd"])))
                    py = bottom - mean * plot_height
                    low = bottom - max(0.0, low_ci) * plot_height
                    high = bottom - min(1.0, high_ci) * plot_height
                    parts.append(
                        f'<line x1="{px}" y1="{high:.1f}" x2="{px}" '
                        f'y2="{low:.1f}" stroke="{color}" stroke-width="3"/>'
                    )
                    parts.append(f'<circle cx="{px}" cy="{py:.1f}" r="7" fill="{color}"/>')
                    points[key].append((px, py, 0.0))
                parts.append(_text(px, bottom + 25, str(capacity), 13))
            parts.append(
                _text(left + plot_width / 2, bottom + 54, "Replay buffer capacity (facts)", 13)
            )
            parts.append(_text(x0 + 14, top + plot_height / 2, "Accuracy", 13, "start"))
            parts.extend(
                [
                    (
                        f'<circle cx="{left + 95}" cy="{y0 + panel_height - 20}" '
                        'r="6" fill="#2563eb"/>'
                    ),
                    _text(left + 108, y0 + panel_height - 15, "Replay retention", 13, "start"),
                    (
                        f'<circle cx="{left + 290}" cy="{y0 + panel_height - 20}" '
                        'r="6" fill="#dc2626"/>'
                    ),
                    _text(left + 303, y0 + panel_height - 15, "Pair generalization", 13, "start"),
                ]
            )
        else:
            parts.append(_text(x0 + panel_width / 2, y0 + 24, "E03B · resource collection", 18))
            group_width = plot_width / len(conditions)
            for index, condition in enumerate(conditions):
                stats = e03b[condition]["resource_collected"]
                mean = float(stats["mean"])
                low_ci = float(stats.get("ci95_low", mean - float(stats["sample_sd"])))
                high_ci = float(stats.get("ci95_high", mean + float(stats["sample_sd"])))
                bar_width = group_width * 0.48
                px = left + index * group_width + group_width * 0.26
                bar_height = mean / 7.0 * plot_height
                py = bottom - bar_height
                parts.append(
                    f'<rect x="{px:.1f}" y="{py:.1f}" width="{bar_width:.1f}" '
                    f'height="{bar_height:.1f}" fill="#0f766e"/>'
                )
                error_top = bottom - min(7.0, high_ci) / 7.0 * plot_height
                error_bottom = bottom - max(0.0, low_ci) / 7.0 * plot_height
                center = px + bar_width / 2
                parts.append(
                    f'<line x1="{center:.1f}" y1="{error_top:.1f}" '
                    f'x2="{center:.1f}" y2="{error_bottom:.1f}" '
                    'stroke="#111827" stroke-width="2"/>'
                )
                parts.append(_text(center, bottom + 19, condition.replace("_", " ")[:17], 10))
                parts.append(_text(center, py - 8, f"{mean:.1f}", 11))
            parts.append(_text(left + plot_width / 2, bottom + 54, "Configured condition", 13))
            parts.append(_text(x0 + 14, top + plot_height / 2, "Units collected", 13, "start"))
    parts.append(
        _text(
            width / 2,
            height - 20,
            ("Error bars show 95% t intervals across seeds; frozen policies receive no Q updates."),
            13,
        )
    )
    parts.append("</svg>")
    data = {
        "seed_set": summary["preregistered_seed_set"],
        "e03a_capacities": {
            str(capacity): {
                "retention_mean": e03a[str(capacity)]["retention_accuracy"]["mean"],
                "retention_sample_sd": e03a[str(capacity)]["retention_accuracy"]["sample_sd"],
                "pair_generalization_mean": e03a[str(capacity)]["generalization_accuracy"]["mean"],
                "pair_generalization_sample_sd": e03a[str(capacity)]["generalization_accuracy"][
                    "sample_sd"
                ],
            }
            for capacity in capacities
        },
        "e03b_collection": {
            condition: e03b[condition]["resource_collected"] for condition in conditions
        },
    }
    return "\n".join(parts), data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument(
        "--output-root", type=Path, default=Path("results/evidence/goal-03/e03-hardening-plots")
    )
    args = parser.parse_args()
    summary_bytes = args.summary.read_bytes()
    summary = json.loads(summary_bytes)
    svg, plotting_data = _render(summary.get("result", summary))
    run_id = f"e03-plots-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    folder = args.output_root / run_id
    folder.mkdir(parents=True, exist_ok=False)
    figure_path = folder / "goal03-hardening.svg"
    settings_path = folder / "plot-settings.json"
    figure_path.write_text(svg, encoding="utf-8")
    settings = {
        "format": "SVG vector",
        "canvas_pixels": [1400, 720],
        "source_summary": str(args.summary),
        "source_summary_sha256": hashlib.sha256(summary_bytes).hexdigest(),
        "source_run_id": summary["run_id"],
        "description": (
            "Mean ± sample SD; E03A accuracy by replay capacity and E03B "
            "collected units by condition."
        ),
        "data": plotting_data,
    }
    settings_path.write_text(json.dumps(settings, indent=2, sort_keys=True), encoding="utf-8")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
        ).stdout.strip()
    )
    artifacts = []
    for path in (figure_path, settings_path):
        artifacts.append(
            {
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "run_id": run_id,
        "goal": "03",
        "experiment": "e03-hardening-plots",
        "seed": "not applicable",
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit,
        "worktree_dirty": dirty,
        "configuration": settings,
        "software_device": {"python": "stdlib only"},
        "device": "cpu",
        "artifacts": artifacts,
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(folder)


if __name__ == "__main__":
    main()
