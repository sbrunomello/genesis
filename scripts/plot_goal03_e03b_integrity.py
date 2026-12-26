"""Plot corrected E03B collection and learned-Q coverage by condition as SVG."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape


def render(summary: dict[str, object]) -> str:
    conditions = summary["conditions"]
    assert isinstance(conditions, dict)
    names = list(conditions)
    width, height = 1400, 700
    panels = (
        (70, "resource_collected", "Units collected", 6.0),
        (760, "learned_q_state_coverage", "Learned Q state coverage", 1.0),
    )
    pieces = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="700" y="38" text-anchor="middle" font-family="Arial" '
            'font-size="24">GENESIS E03B · corrected evaluation protocol</text>'
        ),
        (
            f'<text x="700" y="64" text-anchor="middle" font-family="Arial" '
            f'font-size="14">Seeds {min(summary["preregistered_seed_set"])}–'
            f"{max(summary['preregistered_seed_set'])} · mean and 95% t intervals</text>"
        ),
    ]
    for x0, metric, title, maximum in panels:
        left, top, plot_width, plot_height = x0 + 60, 110, 560, 470
        bottom = top + plot_height
        pieces.append(
            f'<text x="{x0 + 330}" y="92" text-anchor="middle" '
            f'font-family="Arial" font-size="18">{escape(title)}</text>'
        )
        pieces.append(
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
            'stroke="#334155"/>'
            f'<line x1="{left}" y1="{bottom}" x2="{left + plot_width}" '
            f'y2="{bottom}" stroke="#334155"/>'
        )
        for tick in range(6):
            value = maximum * tick / 5
            y = bottom - plot_height * tick / 5
            pieces.append(
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" '
                f'y2="{y:.1f}" stroke="#d8dee9"/>'
            )
            pieces.append(
                f'<text x="{left - 10}" y="{y + 5:.1f}" text-anchor="end" '
                f'font-family="Arial" font-size="12">{value:.1f}</text>'
            )
        group = plot_width / len(names)
        for index, condition in enumerate(names):
            stats = conditions[condition][metric]
            mean = float(stats["mean"])
            low = max(0.0, float(stats["ci95_low"]))
            high = min(maximum, float(stats["ci95_high"]))
            cx = left + (index + 0.5) * group
            y_mean = bottom - mean / maximum * plot_height
            y_low = bottom - low / maximum * plot_height
            y_high = bottom - high / maximum * plot_height
            pieces.append(
                f'<line x1="{cx:.1f}" y1="{y_high:.1f}" x2="{cx:.1f}" '
                f'y2="{y_low:.1f}" stroke="#172033" stroke-width="2"/>'
            )
            pieces.append(f'<circle cx="{cx:.1f}" cy="{y_mean:.1f}" r="7" fill="#0f766e"/>')
            pieces.append(
                f'<text x="{cx:.1f}" y="{bottom + 18}" text-anchor="middle" '
                f'font-family="Arial" font-size="9">'
                f"{escape(condition.replace('_', ' '))}</text>"
            )
    pieces.append(
        '<text x="700" y="665" text-anchor="middle" font-family="Arial" '
        'font-size="13">Evaluation epsilon = 0; each point is the across-seed mean.'
        "</text></svg>"
    )
    return "\n".join(pieces)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    raw = args.summary.read_bytes()
    summary = json.loads(raw)
    svg = render(summary)
    run_id = (
        f"e03b-integrity-plot-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )
    folder = Path("results/evidence/goal-03/e03b-evaluation-integrity") / run_id
    folder.mkdir(parents=True, exist_ok=False)
    figure = folder / "e03b-evaluation-integrity.svg"
    settings = folder / "plot-settings.json"
    figure.write_text(svg, encoding="utf-8")
    settings.write_text(
        json.dumps(
            {
                "source_summary": str(args.summary),
                "source_summary_sha256": hashlib.sha256(raw).hexdigest(),
                "metrics": ["resource_collected", "learned_q_state_coverage"],
                "seed_set": summary["preregistered_seed_set"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    artifacts = [
        {
            "path": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in (figure, settings)
    ]
    manifest = {
        "run_id": run_id,
        "goal": "03",
        "experiment": "e03b-integrity-plot",
        "seed": "not applicable",
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit,
        "worktree_dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
            ).stdout.strip()
        ),
        "configuration": {"source_summary": str(args.summary)},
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
