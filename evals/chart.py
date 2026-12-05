"""Draw the README's retrieval-results chart as a light and a dark SVG.

    uv run python -m evals.chart

The numbers are the like-for-like counts in evals/EXPERIMENTS.md (labeled quotes
that reached the answer prompt, over all 34, failed cases included). Update ROWS
there and here together. GitHub shows the dark file to dark-theme readers through
the <picture> element in README.md.
"""

from pathlib import Path
from xml.etree import ElementTree

TOTAL = 34
CAPTION = "Labeled evidence quotes that reach the prompt, out of 34"

ROWS = [
    ("6 nearest passages", 17, "baseline"),
    ("Guarantee each book a share", 18, "dropped"),
    ("Split the question into parts", 19, "dropped"),
    ("300-token chunks, 6 results", 13, "dropped"),
    ("300-token chunks, 16 results", 17, "dropped"),
    ("Retrieve 16, rerank to 6", 21, "kept"),
    ("Retrieve 24, rerank to 6", 26, "kept"),
    ("Retrieve 32, rerank to 6", 29, "kept"),
]

THEMES = {
    "light": {
        "text": "#1f2328", "muted": "#656d76", "track": "#d0d7de",
        "baseline": "#57606a", "dropped": "#afb8c1", "kept": "#d4533f",
    },
    "dark": {
        "text": "#e6edf3", "muted": "#8b949e", "track": "#30363d",
        "baseline": "#8b949e", "dropped": "#484f58", "kept": "#f0866f",
    },
}

WIDTH = 760
LABEL_X, BAR_X, BAR_W, VALUE_X = 16, 330, 330, 744
TOP, ROW_H = 56, 32


def render(theme: str) -> str:
    """Build one SVG document for the named colour theme."""
    c = THEMES[theme]
    height = TOP + ROW_H * len(ROWS) + 16
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{CAPTION}">'
        ),
        f"<title>{CAPTION}</title>",
        '<style>text{font-family:"Segoe UI",-apple-system,Helvetica,Arial,sans-serif}</style>',
        (
            f'<text x="{LABEL_X}" y="30" font-size="13" fill="{c["muted"]}" letter-spacing="0.6">'
            f"{CAPTION.upper()}</text>"
        ),
    ]
    for i, (label, value, tone) in enumerate(ROWS):
        y = TOP + i * ROW_H
        mid = y + 11
        fill = round(BAR_W * value / TOTAL)
        parts += [
            (
                f'<text x="{LABEL_X}" y="{mid + 4}" font-size="14" fill="{c["text"]}">{label}'
                f'<tspan dx="8" font-size="11" fill="{c["muted"]}" letter-spacing="0.8">'
                f"{tone.upper()}</tspan></text>"
            ),
            f'<rect x="{BAR_X}" y="{mid - 5}" width="{BAR_W}" height="10" rx="5" fill="{c["track"]}"/>',
            f'<rect x="{BAR_X}" y="{mid - 5}" width="{fill}" height="10" rx="5" fill="{c[tone]}"/>',
            (
                f'<text x="{VALUE_X}" y="{mid + 4}" font-size="14" text-anchor="end" fill="{c["text"]}">'
                f"{value}/{TOTAL}</text>"
            ),
        ]
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    """Write docs/images/eval-results-light.svg and -dark.svg."""
    out = Path("docs/images")
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        svg = render(theme)
        ElementTree.fromstring(svg)  # fail loudly on malformed XML
        (out / f"eval-results-{theme}.svg").write_text(svg, encoding="utf-8")
        print(f"wrote {out / f'eval-results-{theme}.svg'}")


if __name__ == "__main__":
    main()
