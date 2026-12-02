"""English versions of the figures (``epimodel --lang en ...``).

The plotting code is written with Ukrainian labels. In English mode this module hooks
``Figure.savefig`` so that, just before a PNG is written, it

* translates every piece of figure text (titles, axis labels, tick labels, legends,
  annotations) using the table below,
* maps colours to the Okabe-Ito colour-blind-safe palette (colour maps to viridis),
* uses one font family everywhere,
* saves ``<name>_en.png`` at 300 dpi (the Ukrainian ``<name>.png`` is never touched),
* and fails loudly if any Cyrillic text is left in the figure.

Nothing here changes model logic, parameters, seeds or CSV outputs.
"""

import re
from pathlib import Path

DPI = 300
FONT = "DejaVu Sans"
CYRILLIC = re.compile(r"[Ѐ-ӿ]")

# Terms fixed by the authors (change here to rename them everywhere).
VACCINATION = "Vaccination coverage"
DISPLACEMENT = "Displacement"
HEALTHCARE = "Healthcare capacity"
WASH = "WASH (water, sanitation, hygiene)"

# Ukrainian phrase -> English. Applied longest-first, so composite phrases win over parts.
TRANSLATIONS = {
    # --- disease and scenario names
    "Гепатит А": "Hepatitis A",
    "Дифтерія": "Diphtheria",
    "Кашлюк": "Pertussis",
    "Кір": "Measles",
    "Поліомієліт": "Poliomyelitis",
    "Холера": "Cholera",
    "Базовий (війна продовжується)": "Baseline (war continues)",
    "Припинення вогню + відновлення": "Ceasefire + Recovery",
    "Ескалація": "Escalation",
    # --- model factors
    "Охоплення\nвакцинацією": "Vaccination\ncoverage",
    "Охоплення вакцинацією": VACCINATION,
    "Переміщення\nнаселення": DISPLACEMENT,
    "Переміщення населення (частка)": f"{DISPLACEMENT} (fraction)",
    "Переміщення населення": DISPLACEMENT,
    "Руйнування\nохорони здоров'я": "Healthcare\ncapacity",
    "Руйнування охорони здоров'я": HEALTHCARE,
    "Руйнування ОЗ": HEALTHCARE,
    "Дефіцит\nWASH": "WASH (water,\nsanitation,\nhygiene)",
    "Дефіцит WASH (частка)": f"{WASH}, fraction",
    "Дефіцит WASH": WASH,
    "Ефективне\nR₀": "R_eff",
    "Ефективне R₀": "R_eff",
    "Період\nвійни": "War\nperiod",
    "Період війни": "War period",
    "Рік\n(тренд)": "Year\n(trend)",
    "Рік (тренд)": "Year (trend)",
    # --- axes, legends, panels
    "Хвороба": "Disease",
    "Рік": "Year",
    "Важливість ознаки": "Feature importance",
    "Середня важливість ознаки (всі хвороби)": "Mean feature importance (all diseases)",
    "Зміна середньої захворюваності (%)": "Change in mean incidence (%)",
    "Зміна захворюваності (%)": "Change in incidence (%)",
    "Середня прогнозована\nзахворюваність": "Mean predicted\nincidence",
    "Середня прогнозована захворюваність": "Mean predicted incidence",
    "Прогноз. захв.": "Predicted incidence",
    "Зареєстровані випадки (модельовані)": "Reported cases per year (modeled)",
    "Зареєстровані випадки": "Reported cases per year",
    "Кількість хвороб з R_eff > 1": "Number of diseases with R_eff > 1",
    "Роки одночасного R_eff > 1 (з 9)": "Years with concurrent R_eff > 1 (out of 9)",
    "Критичний\nпоріг": "Critical\nthreshold",
    "← Історичні | Прогноз →": "← Historical | Forecast →",
    "SEIR (історичні)": "SEIR (historical)",
    "SEIR (іст.)": "SEIR (hist.)",
    "SEIR (прогноз)": "SEIR (forecast)",
    # --- titles
    "): Прогноз 2027–2035 за сценаріями": "): Scenario forecast, 2027–2035",
    ": Ансамблевий прогноз з інтервалами невизначеності (R₀ ±20%)": (
        ": Ensemble forecast with uncertainty intervals (R₀ ±20%)"
    ),
    "Прогноз епідемій в Україні 2027–2035: три сценарії": (
        "Epidemic forecast for Ukraine, 2027–2035: three scenarios"
    ),
    "Ризик епідемій: True R_eff за хворобою, сценарієм та роком\n"
    "(червоний = R_eff > 1 = епідемічний потенціал)": (
        "Epidemic risk: true R_eff by disease, scenario and year\n"
        "(R_eff > 1 = epidemic potential; brighter = higher)"
    ),
    "Ризик одночасних епідемій: кількість хвороб з епідемічним потенціалом": (
        "Risk of concurrent epidemics: number of diseases with epidemic potential"
    ),
    "Ризик одночасних спалахів пар хвороб (сценарій ескалації, 2027–2035)": (
        "Risk of concurrent outbreaks of disease pairs (escalation scenario, 2027–2035)"
    ),
    "ML-прогноз (Gradient Boosting): захворюваність 2027–2035": (
        "ML forecast (Gradient Boosting): incidence, 2027–2035"
    ),
    "Порівняння SEIR vs ML (Gradient Boosting): базовий сценарій 2027–2035": (
        "SEIR vs ML (Gradient Boosting) comparison: baseline scenario, 2027–2035"
    ),
    "Агреговані фактори ризику: вплив руйнування інфраструктури\n"
    "на захворюваність (Gradient Boosting, 6 хвороб)": (
        "Aggregated risk factors: effect of infrastructure destruction\n"
        "on incidence (Gradient Boosting, 6 diseases)"
    ),
    "Важливість факторів руйнування інфраструктури\n"
    "для прогнозу захворюваності (Gradient Boosting)": (
        "Importance of infrastructure-destruction factors\n"
        "for incidence forecasts (Gradient Boosting)"
    ),
    "2D Partial Dependence:\nвзаємодія переміщення × WASH дефіцит": (
        "2D Partial Dependence:\ninteraction of displacement × WASH"
    ),
    "A) Важливість факторів (Gradient Boosting)": "A) Factor importance (Gradient Boosting)",
    "B) Tornado: чутливість до ±1 SD": "B) Tornado: sensitivity to ±1 SD",
    "ML-аналіз впливу руйнування інфраструктури на епідемічний ризик в Україні": (
        "ML analysis of the impact of infrastructure destruction on epidemic risk in Ukraine"
    ),
    "Partial Dependence: вплив факторів руйнування інфраструктури на захворюваність\n"
    "(Gradient Boosting, pooled model | червона лінія = рівень 2026 р.)": (
        "Partial dependence: effect of infrastructure-destruction factors on incidence\n"
        "(Gradient Boosting, pooled model | dashed line = 2026 level)"
    ),
    "SHAP: важливість факторів за хворобою": "SHAP: feature importance by disease",
    "SHAP: вплив факторів на log(захворюваність)\n(Gradient Boosting, pooled model, n=78)": (
        "SHAP: effect of factors on log(incidence)\n(Gradient Boosting, pooled model, n=78)"
    ),
    "SHAP: середня абсолютна важливість факторів\n(Gradient Boosting, pooled model)": (
        "SHAP: mean absolute feature importance\n(Gradient Boosting, pooled model)"
    ),
    "Tornado діаграма: чутливість захворюваності\nдо зміни кожного фактору на ±1 SD\n"
    "(червоний = зростання ризику, зелений = зниження)": (
        "Tornado diagram: sensitivity of incidence\nto a ±1 SD change in each factor\n"
        "(orange-red = risk increase, green = decrease)"
    ),
    "Порівняння ML-моделей: Gradient Boosting vs Ridge Regression\n(базовий сценарій, 2027–2035)": (
        "Comparison of ML models: Gradient Boosting vs Ridge Regression\n"
        "(baseline scenario, 2027–2035)"
    ),
    "Source: ЦГЗ МОЗ України (phc.org.ua)": (
        "Source: Center for Public Health of the Ministry of Health of Ukraine (phc.org.ua)"
    ),
    "   Source: ЦГЗ МОЗ України (phc.org.ua)": (
        "   Source: Center for Public Health, Ministry of Health of Ukraine (phc.org.ua)"
    ),
}
_PHRASES = sorted(TRANSLATIONS, key=len, reverse=True)
_DUPLICATE_NAME = re.compile(r"^(?P<n>[A-Za-z][A-Za-z ]+?) \((?P=n)\)")


def translate(text: str) -> str:
    """Ukrainian -> English; raises if Cyrillic survives (so no figure ships half-translated)."""
    if not CYRILLIC.search(text):
        return text
    for phrase in _PHRASES:
        if phrase in text:
            text = text.replace(phrase, TRANSLATIONS[phrase])
    text = _DUPLICATE_NAME.sub(r"\g<n>", text)  # "Measles (Measles): ..." -> "Measles: ..."
    if CYRILLIC.search(text):
        raise ValueError(f"No English translation for figure text: {text!r}")
    return text


# --------------------------------------------------------------------------------------
# Colour-blind-safe colours (Okabe & Ito, 2008)
# --------------------------------------------------------------------------------------
BLUE, VERMILLION, GREEN = "#0072B2", "#D55E00", "#009E73"
ORANGE, PURPLE, SKY, YELLOW = "#E69F00", "#CC79A7", "#56B4E9", "#F0E442"
_CYCLE = [BLUE, VERMILLION, GREEN, ORANGE, PURPLE, SKY, YELLOW]

COLOR_MAP = {}
for _target, _hexes in {
    BLUE: ["#1976d2", "#1e88e5", "#2196f3", "#42a5f5", "#0000ff", "#1f77b4"],
    # red family; scenario "baseline" and "measles" share #e53935, so they share a colour
    VERMILLION: ["#e53935", "#f44336", "#ef5350", "#d32f2f", "#bf360c", "#ff0000", "#d62728"],
    GREEN: ["#43a047", "#4caf50", "#388e3c", "#008000", "#2ca02c"],
    ORANGE: [
        "#ff9800",
        "#fb8c00",
        "#ffa726",
        "#f57c00",
        "#ff8f00",
        "#e65100",
        "#ffa500",
        "#ff7f0e",
    ],
    PURPLE: ["#9c27b0", "#ab47bc", "#8e24aa", "#e91e63", "#800080", "#9467bd"],
    SKY: ["#00acc1", "#17becf"],
    YELLOW: ["#fdd835"],
    # escalation (dark red) must differ from baseline (red) and ceasefire (green)
    "#000000": [],
}.items():
    for _h in _hexes:
        COLOR_MAP[_h] = _target
for _target in [BLUE, VERMILLION, GREEN, ORANGE, PURPLE, SKY, YELLOW]:
    COLOR_MAP[_target.lower()] = _target  # already safe: a second pass must not change it
COLOR_MAP["#b71c1c"] = PURPLE  # escalation scenario
COLOR_MAP["#795548"] = "#795548"  # brown: already distinguishable, keep

SAFE_CMAPS = {"viridis", "cividis", "plasma", "magma", "inferno", "YlOrRd", "YlOrBr"}
REPLACEMENT_CMAP = "viridis"


def _is_saturated(rgb):
    import colorsys

    _, s, v = colorsys.rgb_to_hsv(*rgb[:3])
    return s > 0.3 and v > 0.25


def _recolor(fig):
    """Swap colours for the colour-blind-safe palette. Distinct inputs stay distinct."""
    from matplotlib import colors as mc
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    fallback = {}

    def conv(c):
        try:
            rgba = mc.to_rgba(c)
        except (ValueError, TypeError):
            return c
        h = mc.to_hex(rgba).lower()
        if h in COLOR_MAP:
            out = COLOR_MAP[h]
        elif _is_saturated(rgba):
            # unmapped colour (e.g. seaborn palettes): injective assignment, in order of use
            if h not in fallback:
                fallback[h] = _CYCLE[len(fallback) % len(_CYCLE)]
            out = fallback[h]
        else:
            return c  # greys, black, white, pale fills
        r, g, b, _ = mc.to_rgba(out)
        return (r, g, b, rgba[3])

    for art in fig.findobj():
        if isinstance(art, Line2D):
            art.set_color(conv(art.get_color()))
            art.set_markerfacecolor(conv(art.get_markerfacecolor()))
            art.set_markeredgecolor(conv(art.get_markeredgecolor()))
        elif isinstance(art, Collection):
            if isinstance(art, ScalarMappable) and art.get_array() is not None:
                if art.get_cmap().name not in SAFE_CMAPS:
                    art.set_cmap(REPLACEMENT_CMAP)
                continue
            for getter, setter in (
                (art.get_facecolor, art.set_facecolor),
                (art.get_edgecolor, art.set_edgecolor),
            ):
                cols = getter()
                if len(cols):
                    setter([conv(c) for c in cols])
        elif isinstance(art, Patch):
            art.set_facecolor(conv(art.get_facecolor()))
            art.set_edgecolor(conv(art.get_edgecolor()))
        elif isinstance(art, ScalarMappable) and art.get_array() is not None:
            if art.get_cmap().name not in SAFE_CMAPS:
                art.set_cmap(REPLACEMENT_CMAP)
        if isinstance(art, Text):
            art.set_color(conv(art.get_color()))


def _fix_annotation_contrast(fig):
    """Heatmap numbers were black/white for the old colour map; re-pick for the new one."""
    from matplotlib.collections import QuadMesh

    for ax in fig.axes:
        mappables = list(ax.images) + [m for m in ax.collections if isinstance(m, QuadMesh)]
        if len(mappables) != 1 or mappables[0].get_array() is None:
            continue
        mappable = mappables[0]
        for text in ax.texts:
            try:
                value = float(text.get_text())
            except ValueError:
                continue
            r, g, b, _ = mappable.get_cmap()(mappable.norm(value))
            text.set_color("white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else "black")


def _translate_axis_ticks(axis):
    labels = [t.get_text() for t in axis.get_ticklabels()]
    if not any(CYRILLIC.search(s) for s in labels):
        return
    ax = axis.axes
    lim = ax.get_xlim() if axis is ax.xaxis else ax.get_ylim()
    locs = axis.get_ticklocs()
    axis.set_ticks(locs)
    axis.set_ticklabels([translate(s) for s in labels])
    (ax.set_xlim if axis is ax.xaxis else ax.set_ylim)(lim)


def localize_figure(fig):
    """Translate text, recolour and set the font on one figure (idempotent)."""
    from matplotlib.text import Text

    fig.canvas.draw()  # realise tick labels produced by formatters
    for ax in fig.axes:
        _translate_axis_ticks(ax.xaxis)
        _translate_axis_ticks(ax.yaxis)
    for t in fig.findobj(Text):
        s = t.get_text()
        if CYRILLIC.search(s):
            t.set_text(translate(s))
        t.set_fontfamily(FONT)
    _recolor(fig)
    _fix_annotation_contrast(fig)
    fig.canvas.draw()
    leftovers = [t.get_text() for t in fig.findobj(Text) if CYRILLIC.search(t.get_text())]
    if leftovers:
        raise ValueError(f"Cyrillic text left in figure: {leftovers[:3]}")


_installed = False


def install():
    """Route every PNG save through localize_figure at 300 dpi with an ``_en`` suffix."""
    global _installed
    if _installed:
        return
    import matplotlib as mpl
    from matplotlib.figure import Figure

    mpl.rcParams["font.family"] = FONT
    original = Figure.savefig

    def savefig(self, fname, *args, **kwargs):
        if isinstance(fname, (str, Path)) and str(fname).lower().endswith(".png"):
            path = Path(fname)
            fname = path.with_name(f"{path.stem}_en{path.suffix}")
            kwargs["dpi"] = DPI
            localize_figure(self)
        return original(self, fname, *args, **kwargs)

    Figure.savefig = savefig
    _installed = True
