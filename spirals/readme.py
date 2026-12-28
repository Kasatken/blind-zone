"""Refresh the tables of spirals/README.md from artifacts/spirals/measure.json.   python -m spirals.readme"""
import json, re

from .config import ARTIFACTS, ROOT


def main():
    m = json.loads((ARTIFACTS / "measure.json").read_text())
    pc = lambda v, d=0: f"{100 * v:.{d}f}%".replace(".", ",")
    num = lambda v, d=1: f"{v:.{d}f}".replace(".", ",").removesuffix(",0")
    far = lambda s: "×" + num(m["sharpness"][0] / s)
    P, H = (m["nets"][k] for k in ("plain", "hardened"))
    ci = lambda r: f"{pc(r[0])} ({pc(r[1])}–{pc(r[2])})"
    lost = ["| Во сколько раз дальше | Обычная сеть узнаёт | Закалённая узнаёт | Ложных у обычной | Ложных у закалённой | При равных 5% ложных: обычная | закалённая |", "|---|---|---|---|---|---|---|"]
    fix = ["| Во сколько раз дальше | Обычная: насчитала | с поправкой | Закалённая: насчитала | с поправкой | Интервал 95% |", "|---|---|---|---|---|---|"]
    find = lambda n, s: next(r for r in n["repair"] if r["sharpness"] == s and r["share"] == 0.35)
    for s in (7.8, 5.5, 3.7, 3.0, 2.5, 1.7, 1.3):
        i = m["sharpness"].index(s)
        lost.append(f"| {far(s)} | {ci(P['hit'][i][0])} | {ci(H['hit'][i][0])} | {pc(P['false'][i][0][0], 1)} | {pc(H['false'][i][0][0], 1)} | {pc(P['equal'][i][0][0])} | {pc(H['equal'][i][0][0])} |")
        a, b = find(P, s), find(H, s)
        fix.append(f"| {far(s)} | {pc(a['naive'])} | {pc(a['repaired']) if a['usable'] else 'нечего исправлять'} | {pc(b['naive'])} | {pc(b['repaired'])} | {pc(b['low'])}–{pc(b['high'])} |")
    p = ROOT / "spirals" / "README.md"; text = p.read_text()
    for name, rows in (("lost", lost), ("fix", fix)):
        text, n = re.subn(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _: "\n".join([f"<!-- {name} -->", *rows, f"<!-- /{name} -->"]), text, flags=re.S)
        if n != 1:
            raise SystemExit(f"spirals/README.md: expected one {name} block, found {n}")
    p.write_text(text); print("\n".join(lost + [""] + fix))


if __name__ == "__main__":
    main()
