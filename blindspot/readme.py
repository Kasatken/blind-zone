"""Refresh the results block of README.md from web/public/data/site.json."""
import json, re

from .config import ROOT


def main():
    s = json.loads((ROOT / "web/public/data/site.json").read_text())
    h, a = s["head"], s["map"]["alphas"].index(0.02)
    sp = lambda v: f"{v:,}".replace(",", " ")
    pc = lambda v: f"{100 * v:.1f}%".replace(".", ",")
    pt = lambda v: f"{100 * v:+.1f}".replace(".", ",").replace("-", "−")
    row = lambda name, v: f"| {name} | {pc(v['net'])} | {pc(v['classic'])} | {pt(v['diff'])} ({pt(v['diffCi'][0])} … {pt(v['diffCi'][1])}) | {pc(v['both'])} |"
    real = {r: [o for o in s["real"] if o["role"] == r] for r in ("planet", "false_positive")}
    hit = lambda r, m: pc(sum(o["far"][m] <= 0.02 and o["ok"][m] for o in real[r]) / len(real[r]))
    block = "\n".join([
        f"{sp(s['totals']['injections'])} спрятанных планет, {sp(s['totals']['stars'])} звёзд, порог 2 ложные тревоги на 100 звёзд.",
        "",
        "| | Нейросеть | Лучшая классика | Разница, пункты (95%) | Вместе |", "|---|---|---|---|---|",
        row("Все планеты", h["all"]), row("Только фолды 1 и 2, нетронутые при настройке", h["clean"]),
        row("Один транзит за всё время", h["one"]), row("Шесть транзитов и больше", h["many"]),
        row("2,4–4,8 радиуса Земли, год от 4 суток", h["neptunes"]), row("От 6,8 радиуса Земли, год от 20 суток", h["giants"]),
        "", "| Настоящие объекты | Звёзд | Нейросеть | BLS | Одиночный провал |", "|---|---|---|---|---|",
        f"| Известные планеты | {len(real['planet'])} | {hit('planet', 'neural')} | {hit('planet', 'bls')} | {hit('planet', 'single')} |",
        f"| Известные ложные сигналы | {len(real['false_positive'])} | {hit('false_positive', 'neural')} | {hit('false_positive', 'bls')} | {hit('false_positive', 'single')} |"])
    p = ROOT / "README.md"
    p.write_text(re.sub(r"(<!-- results -->\n).*?(\n<!-- /results -->)", lambda m: m[1] + block + m[2], p.read_text(), flags=re.S))
    print(block)


if __name__ == "__main__":
    main()
