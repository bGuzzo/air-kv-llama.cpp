#!/usr/bin/env python3
"""Plot perplexity per KV map from benchmarks/kv-map.*.log as a grouped bar chart.

Run again after adding more logs, for example the 9B model.
No third-party modules are needed, the chart is written as plain SVG.
"""

import html
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "benchmarks"
LOG_GLOB = "kv-map.*.log"
OUT_SVG = "kv-map-ppl.svg"

VARIANTS = ["baseline", "first-2", "first-3", "first-4", "first-5"]
MODEL_RE = re.compile(r"Qwen3\.5-([0-9.]+B)")
SECTION_RE = re.compile(r"^=== (.+?) ===$")
PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")

# one fill and hatch per model size, so the bars stay readable in gray print
STYLES = [
    {"fill": "#bae6fd", "hatch": ""},
    {"fill": "#38bdf8", "hatch": "//"},
    {"fill": "#0c4a6e", "hatch": "xx"},
    {"fill": "#64748b", "hatch": ".."},
]

WIDTH = 960
HEIGHT = 560
LEFT = 78
RIGHT = 24
TOP = 76
BOTTOM = 108


def read_log(path):
    """Return (model_label, {variant: (ppl, err)}) for one benchmark log."""
    model = None
    results = {}
    section = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("Model:"):
            path_arg = line.split(":", 1)[1].strip()
            match = MODEL_RE.search(path_arg)
            model = match.group(1) if match else Path(path_arg).stem
            continue
        match = SECTION_RE.match(line)
        if match:
            section = match.group(1)
            continue
        match = PPL_RE.search(line)
        if match and section:
            results[section] = (float(match.group(1)), float(match.group(2)))
            section = None
    return model, results


def load_logs():
    """Return [(model_label, {variant: (ppl, err)})] sorted by model size."""
    rows = []
    for path in sorted(DATA_DIR.glob(LOG_GLOB)):
        model, results = read_log(path)
        if model and results:
            rows.append((model, results))
    rows.sort(key=lambda row: float(row[0].rstrip("B")))
    return rows


def pattern_id(model_index):
    return f"hatch{model_index}"


def log_ticks(low, high):
    """Return (y_min, y_max, ticks) for a base-10 log axis that contains the data."""
    y_min = 10 ** math.floor(math.log10(low * 0.88))
    y_max = 10 ** math.ceil(math.log10(high * 1.12))
    ticks = []
    decade = y_min
    while decade <= y_max + 1e-9:
        for step in (1, 2, 5):
            value = decade * step
            if y_min - 1e-9 <= value <= y_max + 1e-9:
                ticks.append(value)
        decade *= 10
    return y_min, y_max, ticks


def render_svg(rows, variants, out_path):
    values = [ppl for _, results in rows for ppl, _ in results.values()]
    y_min, y_max, ticks = log_ticks(min(values), max(values))
    plot_w = WIDTH - LEFT - RIGHT
    plot_h = HEIGHT - TOP - BOTTOM
    group_w = plot_w / max(len(variants), 1)
    bar_w = group_w * 0.78 / max(len(rows), 1)
    log_floor = math.log10(y_min * 0.7)

    def y_of(value):
        return TOP + plot_h - (math.log10(value) - log_floor) / (
            math.log10(y_max) - log_floor) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        f'<text x="{LEFT}" y="32" font-size="19" font-weight="bold">'
        "WikiText-2 perplexity per KV map (1 chunk, 4096 ctx, FP16 K/V)</text>",
        f'<text x="{LEFT}" y="52" font-size="12" fill="#475569">'
        "Lower is better. Log Y axis. first-N shares the first N full-attention layers.</text>",
        "<defs>",
    ]
    for index in range(len(rows)):
        hatch = STYLES[index % len(STYLES)]["hatch"]
        if hatch:
            parts.append(
                f'<pattern id="{pattern_id(index)}" width="6" height="6" '
                f'patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                f'<path d="M0,0 v6" stroke="#0f172a" stroke-opacity="0.4" stroke-width="1.4"/>'
                "</pattern>"
            )
    parts.append("</defs>")

    for value in ticks:
        parts.append(
            f'<line x1="{LEFT}" y1="{y_of(value):.1f}" x2="{WIDTH - RIGHT}" '
            f'y2="{y_of(value):.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{LEFT - 8}" y="{y_of(value) + 4:.1f}" font-size="11" '
            f'fill="#475569" text-anchor="end">{value:g}</text>'
        )

    parts.append(
        f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{TOP + plot_h}" '
        'stroke="#94a3b8" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{LEFT}" y1="{TOP + plot_h}" x2="{WIDTH - RIGHT}" '
        f'y2="{TOP + plot_h}" stroke="#94a3b8" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="18" y="{TOP + plot_h / 2:.1f}" font-size="12" fill="#334155" '
        'text-anchor="middle" transform="rotate(-90 18 '
        f'{TOP + plot_h / 2:.1f})">Perplexity (lower is better)</text>'
    )

    for group_index, variant in enumerate(variants):
        center = LEFT + group_w * (group_index + 0.5)
        parts.append(
            f'<text x="{center:.1f}" y="{TOP + plot_h + 22}" font-size="12" '
            f'text-anchor="middle">{html.escape(variant)}</text>'
        )
        for model_index, (model, results) in enumerate(rows):
            if variant not in results:
                continue
            ppl, _ = results[variant]
            style = STYLES[model_index % len(STYLES)]
            x = center - bar_w * len(rows) / 2 + bar_w * model_index
            top = y_of(ppl)
            height = TOP + plot_h - top
            parts.append(
                f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar_w - 2:.1f}" '
                f'height="{height:.1f}" fill="{style["fill"]}" fill-opacity="0.92" '
                'stroke="#0f172a" stroke-width="0.6"/>'
            )
            if style["hatch"]:
                parts.append(
                    f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar_w - 2:.1f}" '
                    f'height="{height:.1f}" fill="url(#{pattern_id(model_index)})"/>'
                )
            parts.append(
                f'<text x="{x + (bar_w - 2) / 2:.1f}" y="{top - 5:.1f}" font-size="10" '
                f'text-anchor="middle">{ppl:.2f}</text>'
            )

    legend_y = TOP + plot_h + 62
    parts.append(
        f'<text x="{LEFT}" y="{legend_y - 18}" font-size="12" font-weight="bold">'
        "Model (fill and hatch)</text>"
    )
    for model_index, (model, _) in enumerate(rows):
        x = LEFT + model_index * 150
        style = STYLES[model_index % len(STYLES)]
        parts.append(
            f'<rect x="{x}" y="{legend_y - 10}" width="16" height="12" '
            f'fill="{style["fill"]}" stroke="#0f172a" stroke-width="0.6"/>'
        )
        if style["hatch"]:
            parts.append(
                f'<rect x="{x}" y="{legend_y - 10}" width="16" height="12" '
                f'fill="url(#{pattern_id(model_index)})"/>'
            )
        parts.append(
            f'<text x="{x + 22}" y="{legend_y}" font-size="12">'
            f'Qwen3.5-{html.escape(model)}</text>'
        )

    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n")


def print_table(rows, variants):
    width = 18
    print(f"{'variant':<10}" + "".join(f"{'Qwen3.5-' + m:>{width}}" for m, _ in rows))
    for variant in variants:
        cells = []
        for _, results in rows:
            if variant not in results:
                cells.append(f"{'-':>{width}}")
                continue
            ppl, _ = results[variant]
            baseline = results.get("baseline", (ppl, 0.0))[0]
            delta = (ppl / baseline - 1.0) * 100.0
            cells.append(f"{ppl:>8.2f} {delta:+6.1f}%".rjust(width))
        print(f"{variant:<10}" + "".join(cells))


def main():
    rows = load_logs()
    if not rows:
        raise SystemExit(f"no benchmark logs found in {DATA_DIR}")
    variants = [v for v in VARIANTS if any(v in results for _, results in rows)]
    out_path = DATA_DIR / OUT_SVG
    render_svg(rows, variants, out_path)
    print_table(rows, variants)
    print("\nDelta column: change against the baseline of the same model.")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
