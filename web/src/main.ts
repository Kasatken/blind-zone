import "@fontsource-variable/sofia-sans/wght.css";
import "@fontsource-variable/sofia-sans-extra-condensed/wght.css";
import "./style.css";
import { loadSite } from "./data";
import { setupGame } from "./game";
import { applyText, getLang, num, setLang, t } from "./i18n";
import { setupLab } from "./lab";
import { drawByTransits, drawMap, setupMap, setupMapTips } from "./map";
import { drawReal, setupRealTips } from "./real";
import { story } from "./story";
import { $ } from "./ui";

function langButton(): void {
  const other = getLang() === "ru" ? "en" : "ru", b = $("#lang");
  b.lang = other; b.textContent = other === "en" ? "English" : "Русский"; // lang picks the right Cyrillic letterforms
}

async function start(): Promise<void> {
  applyText();
  langButton();
  let data;
  try { data = await loadSite(); } catch { $("#labCaption").textContent = t("loadErr"); return; }
  const { site } = data, relab = setupLab(data, () => drawMap(site)), regame = setupGame(data);
  const texts = () => {
    applyText();
    langButton();
    document.querySelector("[data-t=mapP]")!.textContent = t("mapP", { inj: num(site.totals.injections), st: num(site.totals.stars) });
    $("#foot").textContent = t("foot");
    setupMap(site); drawReal(site); story(site);
  };
  texts(); setupMapTips(); setupRealTips();
  let width = innerWidth, timer = 0;
  addEventListener("resize", () => {
    if (innerWidth === width) return;               // phones fire this when the address bar hides
    width = innerWidth; clearTimeout(timer);
    timer = window.setTimeout(() => { drawMap(site); drawByTransits(site); drawReal(site); }, 150);
  });
  $("#lang").addEventListener("click", () => { setLang(getLang() === "ru" ? "en" : "ru"); texts(); relab(); regame(); });
}
void start();
