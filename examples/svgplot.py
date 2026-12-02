"""Tiny dependency-free SVG charts for the demo (line chart and horizontal bars).

Static images for a README: thin 2px lines, recessive grid, a legend plus
direct labels, text in text colours (never series colours), and light/dark
styles chosen by the viewer's colour scheme.
"""

from __future__ import annotations

import math
from html import escape

FONT = 'system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif'

STYLE = f"""<style>
  .t {{ font: 600 15px {FONT}; fill: #191919; }}
  .s {{ font: 12.5px {FONT}; fill: #666666; }}
  .ax {{ font: 11px {FONT}; fill: #666666; }}
  .lab {{ font: 12px {FONT}; fill: #191919; }}
  .labb {{ font: 600 12px {FONT}; fill: #191919; }}
  .grid {{ stroke: #e8e8e8; stroke-width: 1; }}
  .base {{ stroke: #b8b8b8; stroke-width: 1; }}
  .c1 {{ stroke: #257de0; }} .f1 {{ fill: #257de0; }}
  .c2 {{ stroke: #f47230; }} .f2 {{ fill: #f47230; }}
  .bg {{ fill: #ffffff; stroke: #e1e4e8; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill: #191919; stroke: #30363d; }}
    .t, .lab, .labb {{ fill: #efefef; }}
    .s, .ax {{ fill: #9c9c9c; }}
    .grid {{ stroke: #333333; }}
    .base {{ stroke: #5a5a5a; }}
    .c1 {{ stroke: #338ced; }} .f1 {{ fill: #338ced; }}
    .c2 {{ stroke: #e76624; }} .f2 {{ fill: #e76624; }}
  }}
</style>"""


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi == lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 10 or v == int(v) else f"{v:,.1f}"


def _header(w, h, title, subtitle, desc):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-labelledby="ti de">',
            f'<title id="ti">{escape(title)}</title><desc id="de">{escape(desc)}</desc>', STYLE,
            # own surface: GitHub's page theme can differ from the OS colour scheme the
            # SVG's media query sees, so the chart carries its own matching background
            f'<rect class="bg" x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="6"/>',
            f'<text class="t" x="16" y="26">{escape(title)}</text>',
            f'<text class="s" x="16" y="46">{escape(subtitle)}</text>']


def line_chart(path, title, subtitle, x, series, y_label, x_label, desc, width=780, height=340):
    """series: list of (name, y_values, slot 1|2, end_label)."""
    left, right, top, bottom = 66, 196, 90, 48
    pw, ph = width - left - right, height - top - bottom
    ys = [v for _, y, _, _ in series for v in y if v == v]
    lo, hi = min(ys + [0.0]), max(ys + [0.0])
    ticks = _nice_ticks(lo, hi)
    lo, hi = ticks[0], ticks[-1]
    x0, x1 = x[0], x[-1]
    sx = lambda v: left + (v - x0) / (x1 - x0) * pw  # noqa: E731
    sy = lambda v: top + (hi - v) / (hi - lo) * ph  # noqa: E731

    out = _header(width, height, title, subtitle, desc)
    # legend
    lx = 16
    for name, _, slot, _ in series:
        out.append(f'<line class="c{slot}" x1="{lx}" y1="66" x2="{lx + 18}" y2="66" stroke-width="2.5" stroke-linecap="round"/>')
        out.append(f'<text class="lab" x="{lx + 24}" y="70">{escape(name)}</text>')
        lx += 34 + 6.6 * len(name)
    # grid + y axis
    for t in ticks:
        cls = "base" if t == 0 else "grid"
        out.append(f'<line class="{cls}" x1="{left}" y1="{sy(t):.1f}" x2="{left + pw}" y2="{sy(t):.1f}"/>')
        out.append(f'<text class="ax" x="{left - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{_fmt(t)}</text>')
    out.append(f'<text class="ax" x="{left - 44}" y="{top + ph / 2:.1f}" text-anchor="middle" '
               f'transform="rotate(-90 {left - 44} {top + ph / 2:.1f})">{escape(y_label)}</text>')
    # x axis
    for t in _nice_ticks(x0, x1, 6):
        if x0 <= t <= x1:
            out.append(f'<text class="ax" x="{sx(t):.1f}" y="{top + ph + 16}" text-anchor="middle">{_fmt(t)}</text>')
    out.append(f'<text class="ax" x="{left + pw / 2:.1f}" y="{height - 6}" text-anchor="middle">{escape(x_label)}</text>')
    # lines (downsampled) + direct labels at the end
    ends = []
    for name, y, slot, end_label in series:
        step = max(1, len(x) // 900)
        pts = " ".join(f"{sx(x[i]):.1f},{sy(y[i]):.1f}" for i in range(0, len(x), step) if y[i] == y[i])
        out.append(f'<polyline class="c{slot}" fill="none" stroke-width="2" stroke-linejoin="round" '
                   f'stroke-linecap="round" points="{pts}"/>')
        ends.append([sy(y[-1]), slot, end_label])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels from colliding
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 30)
    for yy, slot, end_label in ends:
        lines = end_label.split("\n")
        out.append(f'<line class="c{slot}" x1="{left + pw + 8}" y1="{yy:.1f}" x2="{left + pw + 18}" y2="{yy:.1f}" '
                   f'stroke-width="2.5" stroke-linecap="round"/>')
        for j, ln in enumerate(lines):
            cls = "labb" if j == 0 else "ax"
            out.append(f'<text class="{cls}" x="{left + pw + 24}" y="{yy + 4 + 14 * j:.1f}">{escape(ln)}</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def hbar_chart(path, title, subtitle, items, x_label, desc, width=780, label_w=300):
    """items: list of (label, value, value_text, slot)."""
    bar_h, gap, top, bottom = 24, 16, 70, 44
    height = top + len(items) * (bar_h + gap) + bottom
    pw = width - label_w - 150
    vmax = max(v for _, v, _, _ in items) or 1.0
    out = _header(width, height, title, subtitle, desc)
    base_x = label_w
    for i, (label, v, vtxt, slot) in enumerate(items):
        y = top + i * (bar_h + gap)
        out.append(f'<text class="lab" x="{label_w - 12}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="end">{escape(label)}</text>')
        w = v / vmax * pw
        if w >= 1:
            r = min(4, w)  # square at the baseline, 4px rounded data end
            out.append(f'<path class="f{slot}" d="M{base_x},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} '
                       f'v{bar_h - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"/>')
        elif v > 0:
            out.append(f'<rect class="f{slot}" x="{base_x}" y="{y}" width="2" height="{bar_h}"/>')
        out.append(f'<text class="labb" x="{base_x + max(w, 2) + 8:.1f}" y="{y + bar_h / 2 + 4:.1f}">{escape(vtxt)}</text>')
    out.append(f'<line class="base" x1="{base_x}" y1="{top - 6}" x2="{base_x}" y2="{height - bottom + 2}"/>')
    out.append(f'<text class="ax" x="{base_x}" y="{height - 12}">{escape(x_label)}</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
