"""Render the ablation table as an SVG bar chart.

SVG written by hand rather than with matplotlib: the chart is a committed
artifact the README links to, and adding a plotting dependency for four bars
would break the rule that the evaluation path needs nothing but the standard
library. SVG also stays crisp on GitHub at any zoom.

    python -m eval.plot_results eval/results_local_dense.json docs/images/retrieval-benchmark.svg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# GitHub renders images against either a light or a dark page, and honours no
# CSS media query in an <img>-embedded SVG. These colours are chosen to hold
# contrast on both rather than to look ideal on one.
PALETTE = {
    "bm25_only": "#b45309",
    "dense_only": "#15803d",
    "hybrid_rrf": "#1d4ed8",
}
LABELS = {
    "bm25_only": "BM25 only",
    "dense_only": "Dense only",
    "hybrid_rrf": "Hybrid (RRF)",
}
METRICS = [("recall@5", "recall@5"), ("mrr", "MRR"), ("ndcg@5", "nDCG@5")]


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(results: dict[str, dict], de_key: str = "hit_rate@5_de") -> str:
    variants = [v for v in ("bm25_only", "dense_only", "hybrid_rrf") if v in results]
    groups = [*METRICS, (de_key, "German hit-rate")]

    pad_left, pad_top = 60, 56
    group_w, bar_w, gap = 150, 34, 8
    plot_h = 200
    width = pad_left + group_w * len(groups) + 30
    height = pad_top + plot_h + 96

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
        f'<rect width="{width}" height="{height}" fill="none"/>',
        f'<text x="{pad_left}" y="26" font-size="15" font-weight="600" fill="#888">'
        f"Retrieval quality — multilingual MiniLM, n=18</text>",
    ]

    # Gridlines at 0.00 .. 1.00
    for i in range(5):
        value = i / 4
        y = pad_top + plot_h - value * plot_h
        out.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - 30}" y2="{y:.1f}" '
            f'stroke="#888" stroke-opacity="0.25" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{pad_left - 10}" y="{y + 4:.1f}" font-size="11" fill="#888" '
            f'text-anchor="end">{value:.2f}</text>'
        )

    for gi, (metric_key, group_label) in enumerate(groups):
        group_x = pad_left + gi * group_w
        total_w = len(variants) * bar_w + (len(variants) - 1) * gap
        start_x = group_x + (group_w - total_w) / 2

        for vi, variant in enumerate(variants):
            raw = results[variant].get(metric_key, 0.0)
            value = float(raw) if isinstance(raw, (int, float)) else 0.0
            bar_h = max(value * plot_h, 1.0)
            x = start_x + vi * (bar_w + gap)
            y = pad_top + plot_h - bar_h
            out.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" '
                f'rx="3" fill="{PALETTE[variant]}"/>'
            )
            out.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" font-size="10.5" '
                f'fill="#888" text-anchor="middle">{value:.2f}</text>'
            )

        out.append(
            f'<text x="{group_x + group_w / 2:.1f}" y="{pad_top + plot_h + 22}" '
            f'font-size="12" font-weight="500" fill="#888" text-anchor="middle">'
            f"{_escape(group_label)}</text>"
        )

    legend_y = pad_top + plot_h + 52
    legend_x = pad_left
    for variant in variants:
        out.append(
            f'<rect x="{legend_x}" y="{legend_y - 9}" width="11" height="11" rx="2" '
            f'fill="{PALETTE[variant]}"/>'
        )
        out.append(
            f'<text x="{legend_x + 17}" y="{legend_y}" font-size="11.5" fill="#888">'
            f"{_escape(LABELS[variant])}</text>"
        )
        legend_x += 110

    out.append(
        f'<text x="{pad_left}" y="{legend_y + 26}" font-size="11" fill="#888">'
        f"Dense and hybrid tie at recall 1.00 — the benchmark has saturated; "
        f"hybrid trails dense on MRR and nDCG.</text>"
    )
    out.append("</svg>")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    source = Path(args[0]) if args else Path("eval/results_local_dense.json")
    target = Path(args[1]) if len(args) > 1 else Path("docs/images/retrieval-benchmark.svg")

    if not source.exists():
        print(f"no results at {source}; run: make ablation-dense")
        return 1

    results = json.loads(source.read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(results), encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
