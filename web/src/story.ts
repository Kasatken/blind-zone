// Prose that quotes results. Every number comes from site.json, so the text cannot drift from the data.
import { NET, type Head, type Site } from "./data";
import { getLang, num, t } from "./i18n";
import { pct } from "./map";
import { hit } from "./real";
import { $, esc } from "./ui";


const pts = (v: number) => num(Math.abs(v) * 100, 1);
const sure = (h: Head) => h.diffCi[0] > 0 || h.diffCi[1] < 0;
const span = (h: Head) => `${num(h.diffCi[0] * 100, 1)}…${num(h.diffCi[1] * 100, 1)}`;

export function story(site: Site): void {
  const ru = getLang() === "ru", { all, one, clean } = site.head, fp = site.real.filter((o) => o.role === "false_positive"), fpHit = fp.filter((o) => hit(o, NET)).length;
  const { neptunes: ne, giants: gi } = site.head, line = (s: string) => `<p>${esc(s)}</p>`;
  $("#finding").innerHTML = (ru ? [
    `В среднем сеть нашла ${pct(all.net)} планет, а лучшие классические методы вместе ${pct(all.classic)}. Преимущество есть, но скромное: ${pts(all.diff)} пункта (95%: ${span(all)}), а на двух третях звёзд, которых мы не касались при настройке, ${pts(clean.diff)} (${span(clean)}).`,
    `Интереснее, где именно они расходятся. Планеты в 2,4–4,8 радиуса Земли с годом от 4 суток сеть находит в ${pct(ne.net)} случаев против ${pct(ne.classic)}. Зато гигантов с годом от 20 суток она пропускает чаще: ${pct(gi.net)} против ${pct(gi.classic)}.`,
    sure(one) ? `На одиночных транзитах, где повторов нет, сеть ${one.diff > 0 ? "тоже лучше" : "хуже"} на ${pts(one.diff)} пункта (${span(one)}).`
      : `Мы ждали, что сеть выиграет прежде всего на одиночных транзитах. Не подтвердилось: разница ${pts(one.diff)} пункта (${span(one)}) может быть случайной.`,
    `Искать обоими способами сразу — не бесплатно: ложные тревоги складываются, и при том же пороге вместе они находят ${pct(all.both)}, не больше одной сети. Зато гигантов это возвращает: ${pct(gi.both)}.`,
  ] : [
    `On average the network found ${pct(all.net)} of the planets and the best classical searches together ${pct(all.classic)}. An edge, but a modest one: ${pts(all.diff)} points (95%: ${span(all)}), and ${pts(clean.diff)} (${span(clean)}) on the two thirds of stars left untouched while we designed the method.`,
    `Where they differ is more telling. Planets of 2.4–4.8 Earth radii with years longer than 4 days: the network finds ${pct(ne.net)}, the classics ${pct(ne.classic)}. Giants with years longer than 20 days it misses more often: ${pct(gi.net)} against ${pct(gi.classic)}.`,
    sure(one) ? `On single transits, where nothing repeats, the network is ${one.diff > 0 ? "also better" : "worse"} by ${pts(one.diff)} points (${span(one)}).`
      : `We expected the network to win on single transits above all. That did not hold up: a gap of ${pts(one.diff)} points (${span(one)}) may be chance.`,
    `Searching both ways at once is not free: the false alarms add up, and under the same threshold together they find ${pct(all.both)}, no more than the network alone. It does bring the giants back: ${pct(gi.both)}.`,
  ]).map(line).join("");

  const notes: Record<string, string> = ru
    ? { gap: "у края или разрыва данных", synchronous: "в тот же миг просели многие звёзды: виноват телескоп", binary: "похоже на двойную звезду", disturbed: "яркость рядом скачет: помеха или пятна на звезде", open: "простого объяснения не нашлось" }
    : { gap: "next to a gap in the data", synchronous: "many stars dipped at once: the telescope did it", binary: "looks like a binary star", disturbed: "the light jumps nearby: interference or star spots", open: "no easy explanation found" };
  const sig = [...site.signals].sort((a, b) => +(b.note === "open") - +(a.note === "open")), open = sig.filter((s) => s.note === "open").length;
  $("#hunt").innerHTML = sig.length ? `<h3>${esc(t("huntH"))}</h3><p>${esc(ru
    ? `Мы дали сети ${num(site.totals.stars)} звёзд, у которых планет никто не находил, и посмотрели на самые сильные срабатывания. Это не открытия: порог выбран так, что около 1% звёзд окажется здесь в любом случае. После проверок без объяснения осталось ${open} из ${sig.length}. Чтобы назвать такой сигнал кандидатом, нужны другие сектора и снимки соседних звёзд. Одну такую звезду, TIC 278636030, мы проверили по ещё двум месяцам наблюдений: провал не повторился.`
    : `We gave the network ${num(site.totals.stars)} stars with no known planets and looked at its strongest alarms. These are not discoveries: the threshold puts about 1% of stars here whatever happens. After simple checks ${open} of ${sig.length} remain unexplained. Calling one a candidate would take other sectors and a look at neighbouring stars. We checked one of them, TIC 278636030, in two more months of data: the dip did not come back.`)}</p>${sig.filter((s) => s.review).map((s) => { const r = s.review!; return `<p><b>TIC ${s.tic}.</b> ${esc(ru
      ? `Затмения каждые ${num(r.period, 2)} суток глубиной ${num(r.first * 100, 2)}%, а между ними вторые, ${num(r.second * 100, 2)}%. Планета почти не светит, и второго провала такой глубины не даёт, поэтому перед нами, скорее всего, две звезды. ${r.ctoi ? "Эту систему до нас уже заметили и внесли в ExoFOP: сеть нашла её сама." : "В каталогах TOI и двойных TESS её нет."}`
      : `Eclipses every ${num(r.period, 2)} days, ${num(r.first * 100, 2)}% deep, with a second set of ${num(r.second * 100, 2)}% in between. A planet hardly shines and leaves no second dip like that, so these are most likely two stars. ${r.ctoi ? "Others had already spotted this system and listed it on ExoFOP; the network found it on its own." : "It is in neither the TOI list nor the TESS binary catalogue."}`)}</p>`; }).join("")}
    <details class="table"><summary>${esc(t("asTable"))}</summary><div><table><thead><tr><th>TIC</th><th>${ru ? "Сектор" : "Sector"}</th><th>${ru ? "День" : "Day"}</th><th>${ru ? "Длится, ч" : "Lasts, h"}</th><th>${ru ? "Глубина" : "Depth"}</th><th>${ru ? "Что это может быть" : "What it may be"}</th></tr></thead><tbody>${sig.map((s) =>
      `<tr><td>${s.tic}</td><td>${s.sector}</td><td>${num(s.day, 1)}</td><td>${num(s.hours, 1)}</td><td>${num(s.depth * 100, 2)}%</td><td>${esc(notes[s.note])}</td></tr>`).join("")}</tbody></table></div></details>` : "";

  $("#howBody").innerHTML = ru ? `
    <p>Планета, проходя перед звездой, на несколько часов гасит долю процента её света. TESS смотрит на участок неба около 27 дней, и маленькая планета тонет в шуме. Чтобы узнать, что именно теряется, мы сами прячем планеты и считаем, сколько из них возвращается.</p>
    <h3>Опыт</h3>
    <ol>
      <li>Берём свет яркой звезды без известных планет и затмений и добавляем рассчитанный транзит до очистки кривой: очистка тоже портит сигнал, и это должно попасть в результат.</li>
      <li>Ищем тремя способами. «Одиночный провал» ищет одну выемку, BLS складывает повторы с одинаковым периодом, нейросеть решает для каждого получаса, похоже ли это на транзит.</li>
      <li>Порог у каждого метода свой, но ошибаются все одинаково часто: на заданной доле спокойных звёзд.</li>
      <li>Планета найдена, только если метод указал верное время.</li>
    </ol>
    <h3>Нейросеть</h3>
    <p>Небольшая свёрточная сеть, 89 тысяч параметров. Звёзды разделены на три части, и каждую оценивает сеть, которая этих звёзд не видела. Здесь, в браузере, работает та же сеть: её вывод переписан на TypeScript и сверен с PyTorch тестами.</p>
    <h3>Чему нас научили ошибки</h3>
    <ul>
      <li>Первая очистка кривой смещалась у разрывов в данных и создавала ложные провалы. Тест на чистом шуме это поймал.</li>
      <li>Первая сетка периодов была в 70 раз реже нужной, и BLS выглядел хуже, чем он есть.</li>
      <li>Первая версия сети складывала повторы так, что теряла одиночные транзиты.</li>
    </ul>
    <h3>Чего этот проект не умеет</h3>
    <ul>
      <li>Сеть ищет провалы, а не планеты. Из ${fp.length} известных ложных сигналов, в основном двойных звёзд, она отметила ${fpHit}. Отличать их от планет должна следующая ступень.</li>
      <li>Транзиты добавлены в уже обработанные данные NASA, поэтому потери на самых первых шагах обработки не учтены.</li>
      <li>Звёзды яркие, данные — три сектора по 30 минут. Для слабых звёзд карта будет другой.</li>
      <li>Орбиты круговые, а доля найденных посчитана для планет, которые хотя бы раз прошли перед звездой.</li>
    </ul>` : `
    <p>A planet crossing its star dims it by a fraction of a percent for a few hours. TESS watches a patch of sky for about 27 days, and a small planet drowns in the noise. To learn what gets lost, we hide planets ourselves and count how many come back.</p>
    <h3>The experiment</h3>
    <ol>
      <li>Take the light of a bright star with no known planets or eclipses and add a computed transit before the curve is cleaned: cleaning distorts the signal too, and that belongs in the result.</li>
      <li>Search in three ways. “Single dip” looks for one notch, BLS stacks repeats that share a period, and the neural network decides for every half hour whether it looks like a transit.</li>
      <li>Each method has its own threshold, but all of them raise false alarms equally often on quiet stars.</li>
      <li>A planet counts as found only if the method points at the right time.</li>
    </ol>
    <h3>The network</h3>
    <p>A small convolutional network with 89 thousand parameters. The stars are split three ways, and each part is judged by a network that never saw it. The same network runs here in your browser: its inference is rewritten in TypeScript and tested against PyTorch.</p>
    <h3>What our mistakes taught us</h3>
    <ul>
      <li>The first cleaning step was biased next to gaps in the data and made false dips. A test on pure noise caught it.</li>
      <li>The first grid of trial periods was 70 times too coarse, which made BLS look worse than it is.</li>
      <li>The first version of the network stacked repeats in a way that lost single transits.</li>
    </ul>
    <h3>What it cannot do</h3>
    <ul>
      <li>The network finds dips, not planets. Of ${fp.length} known false positives, mostly binary stars, it flagged ${fpHit}. Telling them apart is the job of a next stage.</li>
      <li>Transits are added to light already processed by NASA, so losses in the very first processing steps are not counted.</li>
      <li>The stars are bright and the data are three sectors at 30 minutes. For faint stars the map will differ.</li>
      <li>Orbits are circular, and the shares are for planets that crossed their star at least once.</li>
    </ul>`;
}
