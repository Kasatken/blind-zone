"""Refresh the results block of README.md from web/public/data/site.json, the pixel check from artifacts/vet, the shape check from artifacts/shape."""
import json, re

from .config import ARTIFACTS, ROOT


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
    text, n = re.subn(r"<!-- results -->.*?<!-- /results -->", lambda m: f"<!-- results -->\n{block}\n<!-- /results -->", p.read_text(), flags=re.S)
    if n != 1:
        raise SystemExit(f"README.md: expected one results block, found {n}")
    table = ARTIFACTS / "vet" / "table.md"
    if table.exists():
        text, n = re.subn(r"<!-- pixels -->.*?<!-- /pixels -->", lambda m: f"<!-- pixels -->\n{table.read_text().strip()}\n<!-- /pixels -->", text, flags=re.S)
        if n != 1:
            raise SystemExit(f"README.md: expected one pixels block, found {n}")
    shape = ARTIFACTS / "shape" / "result.json"
    if shape.exists():
        text, n = re.subn(r"<!-- shape -->.*?<!-- /shape -->", lambda m: f"<!-- shape -->\n{third(json.loads(shape.read_text()))}\n<!-- /shape -->", text, flags=re.S)
        if n != 1:
            raise SystemExit(f"README.md: expected one shape block, found {n}")
    p.write_text(text)
    print(block)


def third(r):
    """Tables of the third stage."""
    pc = lambda v: f"{100 * v:.1f}%".replace(".", ",")
    ci = lambda v: f"{pc(v[0])} ({pc(v[1])}–{pc(v[2])})"
    names = dict(numbers="Простое правило на числах, без кривой", real="Сеть, только настоящие примеры", synthetic="Сеть, только искусственные", tuned="**Сеть, искусственные, потом дообучение на настоящих**")
    lines = ["| Проходит отбор | Известные планеты, 262 | Известные ложные сигналы, 192 |", "|---|---|---|"]
    for name, q in r["chain"].items():
        lines.append(f"| {name[0].upper() + name[1:] if name[0] != 'и' else '…' + name} | {q['planet'][0]}: {ci(q['planet'][1:])} | {q['false_positive'][0]}: {ci(q['false_positive'][1:])} |")
    lines += ["", "| Чем отличать | ROC AUC | Отсеяно ложных | Потеряно планет |", "|---|---|---|---|"]
    lines += [f"| {names[k]} | {r[k]['test_auc']:.3f} | {ci(r[k]['removed'])} | {ci(r[k]['lost'])} |".replace("0.", "0,", 1) for k in names]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
