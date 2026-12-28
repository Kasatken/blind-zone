import type { Method } from "./science";
export type Lang = "ru" | "en";
let lang: Lang = (localStorage.getItem("lang") as Lang) || (navigator.language.startsWith("ru") ? "ru" : "en");
export const getLang = () => lang;
export const setLang = (l: Lang) => { lang = l; localStorage.setItem("lang", l); };
export const locale = () => (lang === "ru" ? "ru-RU" : "en-GB");
export const num = (v: number, d = 0) => v.toLocaleString(locale(), { maximumFractionDigits: d, minimumFractionDigits: d }).replace("-", "−");

const ru = {
  name: "Слепая зона", navMap: "Карта", navGame: "Вы против машины", navReal: "Настоящие планеты", navHow: "Как это сделано", navSpirals: "Спирали",
  title: "Слепая зона: какие планеты не замечает машина",
  h1: "Спрячьте планету от машины",
  lede: "Кривая ниже — настоящий свет звезды, записанный телескопом TESS. Добавьте к ней планету и посмотрите, заметят ли её два классических алгоритма и нейросеть. Всё считается в вашем браузере.",
  radius: "Радиус планеты", period: "Год на планете", star: "Звезда", shuffle: "Сдвинуть планету по орбите",
  starsLab: "Звёзды без известных планет", starsReal: "Звёзды с настоящими планетами",
  tmag: "яркость", rad: "радиус", teff: "температура", sector: "сектор",
  suns: "солнечного", days: "сут", earths: "радиуса Земли", day: "день", hour: "ч",
  found: "Нашёл", foundF: "Нашла", missed: "Не заметил", missedF: "Не заметила", wrong: "Указал не туда", wrongF: "Указала не туда", thinking: "Считает…",
  hidden: "Планета",
  capDepth: "Планета закрывает {d} света звезды и проходит перед ней {n} за 27 дней.",
  capNone: "За время наблюдений планета ни разу не прошла перед звездой. Такую не найдёт никто: сдвиньте её по орбите.",
  capReal: "Это настоящая планета {name}, ничего не добавлено. Ползунки покажут похожую планету у другой звезды.",
  capRule: "Порог одинаковый для всех: 2 ложные тревоги на 100 спокойных звёзд.",
  mapH: "Где заканчивается зрение",
  mapP: "Мы спрятали {inj} планет в кривых {st} звёзд и посчитали, какую долю нашёл каждый метод. Белые клетки — слепая зона: планеты там есть, но в данных их не видно.",
  mapMethod: "Кто ищет", mapFar: "Ложных тревог на 100 звёзд", diff: "Сеть минус классика",
  axisR: "Радиус планеты, радиусов Земли", axisP: "Год на планете, суток", blind: "не видно", allFound: "найдены все",
  netWins: "сеть лучше", classicWins: "классика лучше", yourPlanet: "ваша планета", tried: "Проверено планет",
  byTransits: "Доля найденных планет", nTransits: "Сколько раз планета прошла перед звездой", asTable: "Показать таблицей",
  gameH: "Вы против машины", gameP: "Десять кривых. В семи спрятана планета, в трёх пусто. Нажмите на провал, который похож на транзит, или скажите, что планеты нет.",
  gameStart: "Начать", gameEmpty: "Планеты нет", gameNext: "Дальше", gameEnd: "Показать итог", gameAgain: "Сыграть ещё раз",
  gNote: "Кривые отобраны так, чтобы планету в принципе можно было найти, поэтому счёт алгоритмов здесь выше, чем на карте.", round: "Кривая {i} из {n}", you: "Вы",
  gYes: "Верно, планета здесь: радиус {r} земного, год {p} сут.", gNo: "Планета была в другом месте: радиус {r} земного, год {p} сут.",
  gSkip: "Планета была: радиус {r} земного, год {p} сут.", gEmptyOk: "Верно, здесь пусто.", gEmptyNo: "Здесь пусто: это шум самой звезды или телескопа.",
  gMach: "Из алгоритмов правы: {m}.", gNone: "никто", gResult: "Правильных ответов из {n}",
  realH: "Проверка на настоящих планетах",
  realP: "Синтетика удобна, но проверять надо на небе. Вот {n} звёзд, у которых известные планеты прошли по диску именно в эти 27 дней. Ни одну из них сеть не видела при обучении.",
  realAxisX: "Год на планете, суток", realAxisY: "Радиус, радиусов Земли", realBoth: "нашли и сеть, и классика", realNet: "только сеть", realCl: "только классика", realNo: "не нашёл никто",
  huntH: "Сигналы у звёзд без известных планет", howH: "Как это сделано",
  nextH: "Вторая часть: исчезающие спирали",
  nextP: "С галактиками происходит то же, что с планетами: чем они дальше, тем хуже машина узнаёт в них спираль. Мы отодвигаем настоящие галактики, смотрим, когда сеть сдаётся, и проверяем, можно ли исправить подсчёт.",
  nextGo: "Отодвинуть галактику",
  foot: "Данные: TESS-SPOC, архив MAST (STScI); каталог кандидатов TOI, NASA Exoplanet Archive; каталог затменных двойных TESS (Prša и др., 2022). Проект учебный и не связан с NASA.",
  loadErr: "Не удалось загрузить данные. Проверьте соединение и обновите страницу.",
};
const en: typeof ru = {
  name: "Blind Spot", navMap: "The map", navGame: "You vs the machine", navReal: "Real planets", navHow: "How it works", navSpirals: "Spirals",
  title: "Blind Spot: the planets a machine can't see",
  h1: "Hide a planet from the machine",
  lede: "The curve below is the real light of a star, recorded by the TESS telescope. Add a planet to it and see whether two classical algorithms and a neural network notice. Everything runs in your browser.",
  radius: "Planet radius", period: "Length of its year", star: "Star", shuffle: "Move the planet along its orbit",
  starsLab: "Stars with no known planets", starsReal: "Stars with real planets",
  tmag: "brightness", rad: "radius", teff: "temperature", sector: "sector",
  suns: "solar", days: "days", earths: "Earth radii", day: "day", hour: "h",
  found: "Found it", foundF: "Found it", missed: "Missed it", missedF: "Missed it", wrong: "Pointed elsewhere", wrongF: "Pointed elsewhere", thinking: "Working…",
  hidden: "Planet",
  capDepth: "The planet blocks {d} of the starlight and crosses the star {n} in 27 days.",
  capNone: "The planet never crossed the star while TESS was watching. Nobody can find it: move it along its orbit.",
  capReal: "This is the real planet {name}; nothing was added. The sliders hide a similar one around another star.",
  capRule: "Same bar for everyone: 2 false alarms per 100 quiet stars.",
  mapH: "Where sight runs out",
  mapP: "We hid {inj} planets in the light of {st} stars and counted the share each method found. The pale cells are the blind spot: planets are there, but the data won't show them.",
  mapMethod: "Who is looking", mapFar: "False alarms per 100 stars", diff: "Network minus classics",
  axisR: "Planet radius, Earth radii", axisP: "Length of year, days", blind: "invisible", allFound: "all found",
  netWins: "network better", classicWins: "classics better", yourPlanet: "your planet", tried: "Planets tried",
  byTransits: "Share of planets found", nTransits: "Times the planet crossed its star", asTable: "Show as a table",
  gameH: "You vs the machine", gameP: "Ten curves. Seven hide a planet, three are empty. Click the dip that looks like a transit, or say there is no planet.",
  gameStart: "Start", gameEmpty: "No planet here", gameNext: "Next", gameEnd: "Show the result", gameAgain: "Play again",
  gNote: "These curves were picked so that the planet can be found at all, so the algorithms score higher here than on the map.", round: "Curve {i} of {n}", you: "You",
  gYes: "Right, the planet is here: {r} Earth radii, a {p}-day year.", gNo: "The planet was somewhere else: {r} Earth radii, a {p}-day year.",
  gSkip: "There was a planet: {r} Earth radii, a {p}-day year.", gEmptyOk: "Right, nothing here.", gEmptyNo: "Nothing here: that is noise from the star or the telescope.",
  gMach: "Algorithms that got it right: {m}.", gNone: "none", gResult: "Correct answers out of {n}",
  realH: "Checked against real planets",
  realP: "Synthetic planets are convenient, but the sky is the test. Here are {n} stars whose known planets crossed the disc during these very 27 days. The network saw none of them in training.",
  realAxisX: "Length of year, days", realAxisY: "Radius, Earth radii", realBoth: "found by both", realNet: "network only", realCl: "classics only", realNo: "missed by all",
  huntH: "Signals around stars with no known planets", howH: "How it works",
  nextH: "Part two: vanishing spirals",
  nextP: "What happens to planets happens to galaxies: the farther they are, the worse a machine recognises a spiral. We push real galaxies away, watch when the network gives up, and test whether the count can be repaired.",
  nextGo: "Push a galaxy away",
  foot: "Data: TESS-SPOC light curves, MAST archive (STScI); TESS Objects of Interest, NASA Exoplanet Archive; TESS eclipsing binary catalogue (Prša et al. 2022). A learning project, not affiliated with NASA.",
  loadErr: "The data did not load. Check your connection and reload the page.",
};
export type Key = keyof typeof ru;
export function t(k: Key, v: Record<string, string | number> = {}): string {
  return (lang === "ru" ? ru : en)[k].replace(/\{(\w+)\}/g, (_, n) => String(v[n] ?? ""));
}
export function method(m: Method | "both"): string {
  const r: Record<Method | "both", string> = { both: "Сеть и классика вместе", single: "Одиночный провал", bls: "BLS", net: "Нейросеть", netfold: "Нейросеть", neural: "Нейросеть", classic: "BLS и провал вместе" };
  const e: Record<Method | "both", string> = { both: "Network and classics together", single: "Single dip", bls: "BLS", net: "Neural network", netfold: "Neural network", neural: "Neural network", classic: "BLS and dip together" };
  return (lang === "ru" ? r : e)[m];
}
export function times(n: number): string {
  if (lang === "en") return n === 1 ? "once" : n === 2 ? "twice" : `${n} times`;
  const a = n % 10, b = n % 100;
  return `${n} ${a >= 2 && a <= 4 && (b < 12 || b > 14) ? "раза" : "раз"}`;
}
/** A familiar yardstick for a planet of this size. */
export function sizeName(r: number): string {
  const s: [number, string, string][] = [[1.25, "как Земля", "Earth-size"], [2, "суперземля", "super-Earth"], [3.4, "субнептун", "sub-Neptune"], [5, "как Нептун", "Neptune-size"], [8, "меньше Сатурна", "sub-Saturn"], [10.3, "как Сатурн", "Saturn-size"], [99, "как Юпитер", "Jupiter-size"]];
  const x = s.find((q) => r < q[0])!;
  return lang === "ru" ? x[1] : x[2];
}
export function applyText(): void {
  document.documentElement.lang = lang; document.title = t("title");
  document.querySelectorAll<HTMLElement>("[data-t]").forEach((n) => { n.textContent = t(n.dataset.t as Key); });
}
