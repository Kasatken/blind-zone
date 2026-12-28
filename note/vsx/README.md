# Заявка в VSX: исправить период двойной звезды

**Звезда:** Gaia DR3 5288119487531311232, она же TIC 382437252.
**Что исправляем:** период 3,28785 суток на 10,46921 суток.
**Ничего ещё не отправлено.**

## Сейчас отправить нельзя

В декабре 2026 года VSX [перестал заводить новые аккаунты](https://aavso.org/blog/preparing-for-vsx-2-0/) и примерно с середины января 2027 года приостановит все новые заявки. Новую версию, VSX 2.0, обещают к середине 2027 года. Заявки по почте там не принимают.

Когда VSX 2.0 откроется:

1. Откройте [запись звезды в VSX](https://vsx.aavso.org/index.php?view=detail.top&oid=3579299). 28 декабря 2026 года период там был 3,28785. **Если он уже 10,469, ничего не отправляйте: кто-то успел раньше.**
2. Создайте аккаунт и пройдите обучение для новичков, его обещают сделать обязательным.
3. Нажмите **Revise** и скопируйте поля из таблицы ниже. Форма в новой версии может отличаться.
4. Приложите графики, начиная с `1_phase_plot.png` и `2_old_period.png`.
5. Сохраните черновик, перечитайте и только потом отправляйте.

## Поля формы

| Поле | Что вписать | Было |
|---|---|---|
| Variability type | `EA` | E |
| Period | `10.46921` | 3.28785 |
| Epoch (HJD) | `2459883.0309` | пусто |
| Rise/eclipse dur., % | `2.4` | 9.0% (7,1 часа), посчитано под старый период |
| Other names | `TIC 382437252` и `2MASS J07483945-6327053` | пусто |
| Magnitude range | не менять | 16.67–17.07 G |
| Position | не менять | 07 48 39.48 −63 27 05.4 |
| Spectral type | не менять | F |
| Discoverer | не менять | Gaia collaboration |

**Remarks**

```text
Eccentric system. Secondary minimum at phase 0.585. TESS photometry contaminated by TIC 382437243 (T = 11.3; sep. 37"); the magnitude range is from Gaia and is not affected.
```

**Revision comment**

Коротко, только что изменено и откуда. Модераторы [жалуются](https://forums.aavso.org/t/new-people-submitting-to-vsx-things-to-keep-in-mind/4856) на длинные пояснения от ИИ, поэтому подробности лучше держать для ответов на вопросы.

```text
Type, period, epoch and eclipse duration from TESS data (TESS-SPOC and QLP, 43 sectors), checked against Gaia DR3 epoch photometry. TESS shows no eclipses at the previous period. Analysis done with the help of an AI assistant.
```

**References**

| Name | Bibcode |
|---|---|
| Ricker, G. R.; et al., 2014, Transiting Exoplanet Survey Satellite (TESS) | `2014SPIE.9143E..20R` |
| Caldwell, D. A.; et al., 2020, TESS Science Processing Operations Center FFI Target List Products | `2020RNAAS...4..201C` |
| Huang, C. X.; et al., 2020, Photometry of 10 Million Stars from the First Two Years of TESS Full Frame Images: Part I | `2020RNAAS...4..204H` |
| Gaia collaboration; et al., 2022, Gaia Data Release 3 (Gaia DR3) Part 4 Variability | `2022yCat.1358....0G` |

## Что на графиках

Посмотрите их до отправки: модераторы ждут, что вы понимаете свои данные.

1. **`1_phase_plot.png`.** Все наблюдения сложены с новым периодом. Два чётких провала видны и у Gaia, и у TESS, на одних и тех же местах.
2. **`2_old_period.png`.** Те же данные со старым периодом. У TESS провалы пропали: значит, период неверный.
3. **`3_eclipses.png`.** Затмения крупно. Четыре точки Gaia легли на кривую TESS, хотя измерены за годы до неё.
4. **`4_source_position.png`.** Гаснет именно эта звезда, а не яркая соседка.

## Подробности, если модератор попросит

```text
The previous period of 3.28785 d comes from Gaia DR3, where only four transits fall inside eclipses. One of them lies 9 hours from the eclipse that period predicts. With P = 10.46921 d all four fall on the eclipse profile measured by TESS.

The period (10.469214 +/- 0.000012 d) comes from 138 individually timed minima in 39 sectors, 70 primary and 68 secondary. The two series give the same period separately: 10.469199(15) and 10.469238(20) d. The minima are nearly equal in depth; phase 0 is the slightly deeper one (1.6 sigma).

TESS light curves are those of the bright neighbour TIC 382437243, whose aperture also collects light of this star. Difference images (sectors 1-4 and 13) place the fading source 0.5 to 6 arcsec from this star and 37 to 39 arcsec from the bright one.

Code: github.com/Kasatken/blind-zone, blindspot/triple.py.
```

## Что могут спросить

**Почему вы уверены, что это не яркая соседка?** Gaia видит звёзды по отдельности, и гаснет у неё именно эта. Снимки TESS указывают туда же.

**Почему не 20,94 суток, вдвое больше?** Тогда за один оборот было бы четыре затмения, а у двойной звезды их не больше двух.

**Почему не 5,23, вдвое меньше?** Посередине между главными затмениями провала нет: −42 ± 36 миллионных долей при глубине затмения около 1970.

**Почему второе затмение не посередине?** Орбита вытянутая, и звёзды проходят её части с разной скоростью.

**Какое затмение главное?** Это самое слабое место. Глубины почти равны, разница всего 1,6 сигмы. Если модератор попросит поменять их местами, эпоха станет HJD 2459889.1551, а второй минимум окажется на фазе 0,415. Период не изменится.

**Насколько глубоки затмения на самом деле?** Gaia не застала ни одной середины. По форме кривой TESS минимум должен быть около G = 17,16. Это расчёт, а не измерение, поэтому пределы блеска мы не трогаем.

## Где проверено, что период новый

| Где | Что нашлось |
|---|---|
| VSX, живая запись, 28.12.2026 | 3,28785 |
| Gaia DR3 | 3,28785 |
| Gaia DR4, декабрь 2026 | отмечена как затменная, период не указан, в таблицах затменных двойных и орбит её нет |
| Каталог TESS на 10 001 двойную | нет |
| Все каталоги VizieR по координатам, 5″ (зеркало CfA) | среди каталогов переменных звёзд только VSX и Gaia; контрольная двойная тем же поиском находится |
| ExoFOP | нет записей |
| EROS | не наблюдалась |
| База статей ADS, 28.12.2026 | ни одной статьи, контрольный запрос работает |
| SIMBAD | **не проверен**, сайт недоступен |

## Правила VSX, которые пригодятся

- Новичок может подать только одну заявку, пока её не одобрят. Потом не больше 5 звёзд в неделю.
- Если попросят исправить, ответить нужно за 60 дней, иначе заявку удалят. Черновики живут столько же.
- Прямого запрета на ИИ я не нашёл, но [к таким заявкам относятся настороженно](https://aavso.org/blog/ai-and-vsx/): недавно пришлось отклонить десятки ложных. Полностью эту статью я прочитать не смог, сайт меня не пускает. Прочитайте её до отправки.
- Отвечать модераторам нужно самому и по делу.
