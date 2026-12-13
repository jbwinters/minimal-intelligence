"""Render an interactive view of the actual held-out outcomes."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "study.html"
CHART = ROOT / "recovery.svg"
RESULTS = ROOT.parent / "motion"


def study():
    source = json.loads((RESULTS / "boundary.json").read_text())
    with np.load(RESULTS / "boundary_trials.npz") as data:
        wins = data["wins"]
    assert wins.shape == (9, source["n"], 64)
    rows = []
    for i, record in enumerate(source["rows"]):
        if record["control"] != "compact":
            continue
        series = wins[i].sum(axis=0)
        np.testing.assert_allclose(series / source["n"], record["by_trial"])
        for tag, start in [("rate", 0), ("post", 32), ("last8", 56)]:
            assert wins[i, :, start:].mean() == record[tag]["rate"]
        file = next(r for r in source["files"] if r["parameters"] == record["parameters"])
        rows.append(
            dict(
                size=record["parameters"],
                bytes=file["bytes"],
                tiles=record["bits"],
                wins=series.tolist(),
                intervals=[record[k]["ci"] for k in ("rate", "post", "last8")],
            )
        )
    return dict(n=source["n"], rows=rows)


def render():
    return (
        (ROOT / "summary.html")
        .read_text()
        .replace("__DATA__", json.dumps(study(), separators=(",", ":")))
    )


def recovery_chart():
    """Plot the packed 17-weight deployment, using the same records as the explorer."""
    data = study()
    team = next(row for row in data["rows"] if row["size"] == 17)
    points = " ".join(
        f"{78 + 14 * i},{302 - 220 * wins / data['n']:.2f}" for i, wins in enumerate(team["wins"])
    )
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 360" role="img" aria-labelledby="title desc">',
        '<title id="title">Joint escape rate by round for the packed 17-weight team</title>',
        '<desc id="desc">Success rises, falls sharply when all four pairings change at round 33, then recovers.</desc>',
        '<rect width="1000" height="360" rx="16" fill="#f6f4ec"/>',
        '<g font-family="system-ui, sans-serif" font-size="17" fill="#183931">',
        '<text x="28" y="42" font-size="23" font-weight="bold">Joint escape rate</text>',
        f'<text x="960" y="41" text-anchor="end">17 shared weights · {data["n"]:,} teams</text>',
    ]
    for pct in (0, 25, 50, 75, 100):
        y = 302 - 220 * pct // 100
        lines.append(f'<path d="M78 {y}H960" stroke="#cdd6c9"/>')
        lines.append(f'<text x="65" y="{y + 6}" text-anchor="end">{pct}%</text>')
    for trial in (1, 8, 16, 24, 33, 40, 48, 56, 64):
        x = 78 + 14 * (trial - 1)
        label = "Round 1" if trial == 1 else str(trial)
        lines.append(f'<text x="{x}" y="335" text-anchor="middle">{label}</text>')
    lines.extend(
        [
            '<path d="M526 72V312" stroke="#a2391c" stroke-dasharray="4 4"/>',
            '<text x="526" y="60" text-anchor="middle" fill="#a2391c" font-weight="bold">Pairings change</text>',
            f'<polygon points="78,302 {points} 960,302" fill="#0d6848" fill-opacity=".08"/>',
            f'<polyline points="{points}" fill="none" stroke="#0d6848" stroke-width="4" stroke-linejoin="round"/>',
            "</g></svg>",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    for path, content in [(OUTPUT, render()), (CHART, recovery_chart())]:
        path.write_text(content)
        print(path.name, path.stat().st_size, "bytes")
