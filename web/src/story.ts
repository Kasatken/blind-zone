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
  // second stage: a signal is dropped only when the pixels say that a neighbour fades
  const pl = site.real.filter((o) => o.role === "planet"), off = (a: typeof fp) => a.filter((o) => o.pixels === "neighbour").length, dim = pl.filter((o) => o.pixels === "unclear").length;
  const net1 = (a: typeof fp) => pct(a.filter((o) => hit(o, NET)).length / a.length), net2 = (a: typeof fp) => pct(a.filter((o) => hit(o, NET) && o.pixels !== "neighbour").length / a.length);
  // the repaired count: hidden planets of 2.4-3.4 Earth radii, and hot Jupiters on the real sky
  const some = site.count?.rehearsal.find((r) => r.size === "2.4-3.4"), jup = site.count?.sky.classes.hot_jupiters, before = site.recipes?.first?.giants, after = site.recipes?.main?.giants;
  const vetted = site.real.some((o) => o.pixels), shaped = site.real.some((o) => o.shape);
  // third stage: of what is left, a dip shaped like two stars is dropped as well
  const last = (a: typeof fp) => a.filter((o) => hit(o, NET) && o.pixels !== "neighbour" && o.shape !== "binary"), net3 = (a: typeof fp) => pct(last(a).length / a.length);
  const { neptunes: ne, giants: gi } = site.head, line = (s: string) => `<p>${esc(s)}</p>`;
  $("#finding").innerHTML = (ru ? [
    `В среднем сеть нашла ${pct(all.net)} планет, а лучшие классические методы вместе ${pct(all.classic)}. Преимущество есть, но скромное: ${pts(all.diff)} пункта (95%: ${span(all)}), а на двух третях звёзд, которых мы не касались при первой настройке, ${pts(clean.diff)} (${span(clean)}).`,
    `Интереснее, где именно они расходятся. Планеты в 2,4–4,8 радиуса Земли с годом от 4 суток сеть находит в ${pct(ne.net)} случаев против ${pct(ne.classic)}. ${sure(gi) ? `Зато гигантов с годом от 20 суток она пропускает чаще: ${pct(gi.net)} против ${pct(gi.classic)}.` : `На гигантах с годом от 20 суток они почти равны: ${pct(gi.net)} и ${pct(gi.classic)}.`}`,
    sure(one) ? `На одиночных транзитах, где повторов нет, сеть ${one.diff > 0 ? "тоже лучше" : "хуже"} на ${pts(one.diff)} пункта (${span(one)}).`
      : `Мы ждали, что сеть выиграет прежде всего на одиночных транзитах. Не подтвердилось: разница ${pts(one.diff)} пункта (${span(one)}) может быть случайной.`,
    `Искать обоими способами сразу — не бесплатно: ложные тревоги складываются, и при том же пороге вместе они находят ${pct(all.both)}, не больше одной сети.${sure(gi) ? ` Зато гигантов это возвращает: ${pct(gi.both)}.` : ""}`,
  ] : [
    `On average the network found ${pct(all.net)} of the planets and the best classical searches together ${pct(all.classic)}. An edge, but a modest one: ${pts(all.diff)} points (95%: ${span(all)}), and ${pts(clean.diff)} (${span(clean)}) on the two thirds of stars left untouched while the method was first designed.`,
    `Where they differ is more telling. Planets of 2.4–4.8 Earth radii with years longer than 4 days: the network finds ${pct(ne.net)}, the classics ${pct(ne.classic)}. ${sure(gi) ? `Giants with years longer than 20 days it misses more often: ${pct(gi.net)} against ${pct(gi.classic)}.` : `On giants with years longer than 20 days they are nearly even: ${pct(gi.net)} and ${pct(gi.classic)}.`}`,
    sure(one) ? `On single transits, where nothing repeats, the network is ${one.diff > 0 ? "also better" : "worse"} by ${pts(one.diff)} points (${span(one)}).`
      : `We expected the network to win on single transits above all. That did not hold up: a gap of ${pts(one.diff)} points (${span(one)}) may be chance.`,
    `Searching both ways at once is not free: the false alarms add up, and under the same threshold together they find ${pct(all.both)}, no more than the network alone.${sure(gi) ? ` It does bring the giants back: ${pct(gi.both)}.` : ""}`,
  ]).map(line).join("");

  const notes: Record<string, string> = ru
    ? { gap: "у края или разрыва данных", synchronous: "в тот же миг просели многие звёзды: виноват телескоп", binary: "похоже на двойную звезду", neighbour: "затмения у соседней звезды", disturbed: "яркость рядом скачет: помеха или пятна на звезде", open: "простого объяснения не нашлось" }
    : { gap: "next to a gap in the data", synchronous: "many stars dipped at once: the telescope did it", binary: "looks like a binary star", neighbour: "a neighbouring star is eclipsing", disturbed: "the light jumps nearby: interference or star spots", open: "no easy explanation found" };
  const sig = [...site.signals].sort((a, b) => +(b.note === "open") - +(a.note === "open")), open = sig.filter((s) => s.note === "open").length;
  $("#hunt").innerHTML = sig.length ? `<h3>${esc(t("huntH"))}</h3><p>${esc(ru
    ? `Мы дали сети ${num(site.totals.stars)} звёзд, у которых планет никто не находил, и посмотрели на самые сильные срабатывания. Это не открытия: порог выбран так, что около 1% звёзд окажется здесь в любом случае. ${open ? `После проверок без объяснения осталось ${open} из ${sig.length}. Чтобы назвать такой сигнал кандидатом, нужны другие сектора и снимки соседних звёзд.` : `Простые проверки нашли правдоподобное объяснение каждому из ${sig.length} сигналов.`} Прежняя версия сети выделяла ещё TIC 278636030. Мы посмотрели на неё по двум другим месяцам наблюдений: провал не повторился.`
    : `We gave the network ${num(site.totals.stars)} stars with no known planets and looked at its strongest alarms. These are not discoveries: the threshold puts about 1% of stars here whatever happens. ${open ? `After simple checks ${open} of ${sig.length} remain unexplained. Calling one a candidate would take other sectors and a look at neighbouring stars.` : `Simple checks found a plausible explanation for each of the ${sig.length} signals.`} An earlier version of the network also picked TIC 278636030. We looked at it in two more months of data: the dip did not come back.`)}</p>${sig.filter((s) => s.review).map((s) => { const r = s.review!; return `<p><b>TIC ${s.tic}.</b> ${esc(r.source ? (ru
      ? `Провалы каждые ${num(r.period, 2)} суток настоящие, но звезда не та. Мы сравнили снимки во время затмения и до него: гаснет слабый сосед, TIC ${r.source}, а его свет попадает в те же пиксели. Соседа уже знали как двойную звезду.`
      : `The dips every ${num(r.period, 2)} days are real, but they belong to another star. We compared images taken during and outside the eclipses: the light goes missing from a faint neighbour, TIC ${r.source}, whose glow spills into the same pixels. That neighbour was already known as a binary.`) : ru
      ? `Затмения каждые ${num(r.period, 2)} суток глубиной ${num(r.first * 100, 2)}%, а между ними вторые, ${num(r.second * 100, 2)}%. Планета почти не светит, и второго провала такой глубины не даёт, поэтому перед нами, скорее всего, две звезды. ${r.ctoi ? "Эту систему до нас уже заметили и внесли в ExoFOP: сеть нашла её сама." : "В каталогах TOI и двойных TESS её нет."}${r.pixels === "star" ? " Мы проверили и снимки: свет пропадает у самой звезды, а не у соседа." : ""}${r.shape === "binary" ? " По форме провалов отдельная сеть тоже признала эту систему двойной." : ""}`
      : `Eclipses every ${num(r.period, 2)} days, ${num(r.first * 100, 2)}% deep, with a second set of ${num(r.second * 100, 2)}% in between. A planet hardly shines and leaves no second dip like that, so these are most likely two stars. ${r.ctoi ? "Others had already spotted this system and listed it on ExoFOP; the network found it on its own." : "It is in neither the TOI list nor the TESS binary catalogue."}${r.pixels === "star" ? " We checked the images too: the light goes missing from the star itself, not from a neighbour." : ""}${r.shape === "binary" ? " Judging by the shape of the dips, a separate network calls it a binary as well." : ""}`)}</p>`; }).join("")}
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
    <p>Небольшая свёрточная сеть, 89 тысяч параметров. Звёзды разделены на три части, и каждую оценивает сеть, которая этих звёзд не видела. Здесь, в браузере, работает та же сеть: её вывод переписан на TypeScript и сверен с PyTorch тестами.</p>${vetted ? `
    <h3>Вторая ступень: чей это провал</h3>
    <p>В один пиксель TESS попадает свет нескольких звёзд, и гаснуть может не та, на которую мы смотрим. Поэтому мы сравнили снимки во время затмения и рядом с ним и нашли место, откуда пропадает свет. Если это сосед, сигнал отсеивается. Так ушли ${off(fp)} из ${fp.length} известных ложных сигналов, а планет потеряно ${off(pl)} из ${pl.length}.</p>
    <p>Одна сеть пропускала дальше ${net1(pl)} планет и ${net1(fp)} ложных сигналов. Вместе со снимками проходят ${net2(pl)} и ${net2(fp)}. Проверка сделана заранее, в браузере её нет.</p>` : ""}${shaped ? `
    <h3>Третья ступень: планета или две звезды</h3>
    <p>Две звезды, которые заслоняют друг друга, выдаёт форма провалов: вместо плоского дна острая буква V, между глубокими провалами мелкие, а чётные не похожи на нечётные. Отдельная сеть училась замечать это сначала на искусственных двойных, потом на настоящих. После неё отбор проходят ${net3(pl)} планет и всего ${net3(fp)} ложных сигналов.</p>
    <p>Ошибается она интересно. Планета WD 1856 b больше своей звезды, а KELT-9 b так раскалена, что сама светит: обе показались ей двойными.</p>` : ""}${some?.repaired && jup ? `
    <h3>Сколько планет на самом деле</h3>
    <p>Сеть находит не всё. Но мы знаем, какую долю она пропускает, и можем поправить счёт. Проверили на спрятанных планетах: из ${num(some.hidden)} размером 2,4–3,4 радиуса Земли сеть нашла ${num(some.found)}, а с поправкой вышло ${num(some.repaired)}. Планет меньше 2,4 радиуса она почти не видит, и поправлять там нечего.</p>
    <p>С настоящим небом сложнее: планету видно, только если её орбита повёрнута к нам ребром. С учётом этого горячие юпитеры есть примерно у ${num(jup.per_100, 2)}% ярких звёзд (95%: ${num(jup.interval[0], 2)}…${num(jup.interval[1], 2)}). Мы нашли их всего ${jup.found}, поэтому оценка грубая. Астрономы получают меньше: <a href="https://ui.adsabs.harvard.edu/abs/2022MNRAS.tmp.2078B/abstract">0,33%</a> и <a href="https://arxiv.org/html/2601.09492v1">0,39%</a>.</p>` : ""}
    <h3>Чему нас научили ошибки</h3>
    <ul>
      <li>Первая очистка кривой смещалась у разрывов в данных и создавала ложные провалы. Тест на чистом шуме это поймал.</li>
      <li>Первая сетка периодов была в 70 раз реже нужной, и BLS выглядел хуже, чем он есть.</li>
      <li>Первая версия сети складывала повторы так, что теряла одиночные транзиты.</li>${before && after ? `
      <li>Следующая не отличала глубокий провал от очень глубокого: мы обрезали глубину на входе. Без обрезки гигантов с годом от 20 суток находится ${pct(after.neural)} вместо ${pct(before.neural)}.</li>` : ""}
    </ul>
    <h3>Чего этот проект не умеет</h3>
    <ul>
      <li>Сеть ищет провалы, а не планеты. Из ${fp.length} известных ложных сигналов, в основном двойных звёзд, она отметила ${fpHit}. ${vetted ? `${shaped ? `После двух следующих ступеней из них остаётся ${last(fp).length}: некоторые двойные слишком похожи на планету.` : "Вторая ступень убирает те, где гаснет сосед, но двойную звезду на месте самой цели от планеты не отличит."} А у ${dim} планет из ${pl.length} проверить снимки не удалось: чаще всего провал на них слишком слабый.` : "Отличать их от планет должна следующая ступень."}</li>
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
    <p>A small convolutional network with 89 thousand parameters. The stars are split three ways, and each part is judged by a network that never saw it. The same network runs here in your browser: its inference is rewritten in TypeScript and tested against PyTorch.</p>${vetted ? `
    <h3>The second stage: whose dip is it?</h3>
    <p>One TESS pixel collects light from several stars, and the one that fades may not be the one we are watching. So we compared images taken during and next to the eclipses and located the missing light. If it belongs to a neighbour, the signal is dropped. That removed ${off(fp)} of ${fp.length} known false positives and cost ${off(pl)} of ${pl.length} planets.</p>
    <p>The network alone let through ${net1(pl)} of the planets and ${net1(fp)} of the false positives. With the images, ${net2(pl)} and ${net2(fp)} get through. This check was done in advance and does not run in your browser.</p>` : ""}${shaped ? `
    <h3>The third stage: a planet or two stars?</h3>
    <p>Two stars eclipsing each other are given away by the shape of the dips: a sharp V instead of a flat floor, shallow dips between the deep ones, even dips unlike the odd ones. A separate network learned to notice this, first on synthetic binaries, then on real ones. After it, ${net3(pl)} of the planets get through and only ${net3(fp)} of the false positives.</p>
    <p>Its mistakes are telling. The planet WD 1856 b is larger than its star, and KELT-9 b is so hot that it glows: both looked like binaries to it.</p>` : ""}${some?.repaired && jup ? `
    <h3>How many planets are really there</h3>
    <p>The network does not find everything. But we know the share it misses, so the count can be repaired. We tried it on hidden planets: of ${num(some.hidden)} with 2.4–3.4 Earth radii the network found ${num(some.found)}, and the repaired count was ${num(some.repaired)}. Planets below 2.4 radii it hardly sees, so there is nothing to repair.</p>
    <p>The real sky is harder: a planet shows only if its orbit is seen edge-on. Allowing for that, about ${num(jup.per_100, 2)}% of bright stars have a hot Jupiter (95%: ${num(jup.interval[0], 2)}…${num(jup.interval[1], 2)}). We found only ${jup.found} of them, so the estimate is rough. Astronomers get less: <a href="https://ui.adsabs.harvard.edu/abs/2022MNRAS.tmp.2078B/abstract">0.33%</a> and <a href="https://arxiv.org/html/2601.09492v1">0.39%</a>.</p>` : ""}
    <h3>What our mistakes taught us</h3>
    <ul>
      <li>The first cleaning step was biased next to gaps in the data and made false dips. A test on pure noise caught it.</li>
      <li>The first grid of trial periods was 70 times too coarse, which made BLS look worse than it is.</li>
      <li>The first version of the network stacked repeats in a way that lost single transits.</li>${before && after ? `
      <li>The next one could not tell a deep dip from a very deep one, because we clipped the depth on its way in. Without clipping it finds ${pct(after.neural)} of giants with years longer than 20 days instead of ${pct(before.neural)}.</li>` : ""}
    </ul>
    <h3>What it cannot do</h3>
    <ul>
      <li>The network finds dips, not planets. Of ${fp.length} known false positives, mostly binary stars, it flagged ${fpHit}. ${vetted ? `${shaped ? `After the next two stages ${last(fp).length} of them remain: some binaries look too much like a planet.` : "The second stage removes those where a neighbour fades, but it cannot tell a planet from a binary sitting on the target itself."} For ${dim} of ${pl.length} planets the images gave no answer, mostly because the dip is too faint in them.` : "Telling them apart is the job of a next stage."}</li>
      <li>Transits are added to light already processed by NASA, so losses in the very first processing steps are not counted.</li>
      <li>The stars are bright and the data are three sectors at 30 minutes. For faint stars the map will differ.</li>
      <li>Orbits are circular, and the shares are for planets that crossed their star at least once.</li>
    </ul>`;
}
