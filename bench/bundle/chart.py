"""Generate the README comparison directly from the checked summary table."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = [
    ("bundle", "TiltCal bundle", "#02776c"),
    ("scene", "TiltCal scene", "#829697"),
    ("C pinhole", "COLMAP pinhole", "#38689a"),
    ("C radial", "COLMAP radial", "#38689a"),
    ("C radial2 BA", "COLMAP RADIAL + BA", "#38689a"),
    ("family", "Family focal prior", "#b16923"),
]
GROUPS = [("extra", "DROID wrist"), ("tumnew", "TUM RGB-D"), ("euroc", "EuRoC MAV")]


def main():
    with (HERE / "summary.csv").open() as f:
        rows = {(r["group"], r["method"]): r for r in csv.DictReader(f)}
    graphic = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 422" role="img" aria-labelledby="title desc">',
        '<title id="title">Streams with focal error under 5%</title>',
        '<desc id="desc">TiltCal bundle leads the DROID wrist cohort. COLMAP pinhole gets every TUM stream and COLMAP RADIAL with final bundle adjustment gets every EuRoC stream.</desc>',
        '<rect width="980" height="422" rx="15" fill="#f5f9f8"/>',
        '<g font-family="system-ui, sans-serif" fill="#132e3c">',
    ]

    def text(x, y, s, size=16, weight=500):
        graphic.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    text(28, 41, "Streams with focal error under 5%", 26, 700)
    text(
        28,
        69,
        "32 frames per stream   /   Warnings count as estimates. Refusals count as misses.",
        16,
    )
    for j, (_, label) in enumerate(GROUPS):
        text(261 + 232 * j, 113, label, 18, 700)
    for i, (method, title, color) in enumerate(METHODS):
        y = 151 + i * 41
        text(28, y, title, 17, 700 if i == 0 else 500)
        for j, (group, _) in enumerate(GROUPS):
            row = rows.get((group, method))
            x = 261 + 232 * j
            if not row:
                text(x, y, "No prior used")
                continue
            total, hit = int(row["inputs"]), int(row["below_5_pct"])
            for width, fill in [(143, "#dfe8e7"), (143 * hit / total, color)]:
                graphic.append(
                    f'<rect x="{x}" y="{y - 14}" width="{width:.2f}" height="15" rx="4" fill="{fill}"/>'
                )
            text(x + 153, y, f"{hit}/{total}", 17, 650)
    text(
        28,
        399,
        "DROID and TUM reuse camera families. EuRoC covers two cameras on three flights.",
        15,
    )
    graphic.append("</g></svg>")
    (HERE.parents[1] / "docs" / "bundle.svg").write_text("\n".join(graphic) + "\n")


if __name__ == "__main__":
    main()
