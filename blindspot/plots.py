"""Draw docs/training.svg from the saved training logs. Standard library only: python3 -m blindspot.plots"""
import json

from .config import ARTIFACTS, ROOT

BATCH = 64
W, H, LEFT, RIGHT, TOP, BOTTOM = 860, 390, 64, 150, 38, 56
X_MAX, Y_MIN, Y_MAX = 125, 0.83, 0.90          # thousands of examples; ROC AUC
SHADES = ("#3355d1", "#23264f", "#7384d6")     # one hue family: every line is the same network


def comma(v, digits):
    return f"{v:.{digits}f}".replace(".", ",")


def main():
    x = lambda v: LEFT + v / X_MAX * (W - LEFT - RIGHT)
    y = lambda v: TOP + (Y_MAX - v) / (Y_MAX - Y_MIN) * (H - TOP - BOTTOM)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           'aria-label="Качество сети на проверочных звёздах по ходу обучения, три фолда">',
           "<style>text{font:15px -apple-system,'Segoe UI',Helvetica,Arial,sans-serif;fill:#565c7e}"
           ".s{fill:#23264f;font-weight:600}</style>",
           f'<rect width="{W}" height="{H}" rx="6" fill="#f5f8f8"/>']
    for i in range(4):
        v = 0.84 + 0.02 * i
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#c3cdd0"/>'
                   f'<text x="{LEFT - 10}" y="{y(v) + 5:.1f}" text-anchor="end">{comma(v, 2)}</text>')
    for v in range(0, 121, 20):
        out.append(f'<text x="{x(v):.1f}" y="{H - BOTTOM + 24}" text-anchor="middle">{v}</text>')
    out.append(f'<text x="{(LEFT + W - RIGHT) / 2:.0f}" y="{H - 10}" text-anchor="middle">Показано примеров, тысяч</text>')
    out.append(f'<text class="s" x="{LEFT}" y="{TOP - 14}">ROC AUC</text>')
    for k, shade in enumerate(SHADES):
        hist = json.loads((ARTIFACTS / f"train_fold{k}.json").read_text())["history"]
        pts = [(step * BATCH / 1000, auc) for step, _, auc in hist]
        best = max(pts, key=lambda p: p[1])
        line = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in pts)
        out.append(f'<polyline points="{line}" fill="none" stroke="{shade}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
                   f'<circle cx="{x(best[0]):.1f}" cy="{y(best[1]):.1f}" r="5.5" fill="{shade}" stroke="#f5f8f8" stroke-width="2"/>'
                   f'<text class="s" x="{x(pts[-1][0]) + 14:.1f}" y="{y(pts[-1][1]) + 5:.1f}">Фолд {k}: {comma(best[1], 3)}</text>')
    (ROOT / "docs/training.svg").write_text("\n".join(out + ["</svg>"]) + "\n")


if __name__ == "__main__":
    main()
