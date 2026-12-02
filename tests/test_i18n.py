import ast
import re
from pathlib import Path

import pytest

from epimodel.plotting import i18n

SRC = Path(i18n.__file__).parent.parent
CYR = re.compile(r"[Ѐ-ӿ]")


def _cyrillic_strings():
    for path in SRC.rglob("*.py"):
        if path.name == "i18n.py" or path.parent.name == "data":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if CYR.search(node.value) and len(node.value) < 200:  # skip module docstrings
                    yield pytest.param(node.value, id=f"{path.name}:{node.lineno}")


@pytest.mark.parametrize("text", _cyrillic_strings())
def test_every_ukrainian_figure_string_has_an_english_translation(text):
    assert not CYR.search(i18n.translate(text))


def test_authors_terms_are_used():
    assert i18n.translate("Охоплення вакцинацією") == "Vaccination coverage"
    assert i18n.translate("Переміщення населення") == "Displacement"
    assert i18n.translate("Руйнування охорони здоров'я") == "Healthcare capacity"
    assert i18n.translate("Дефіцит WASH") == "WASH (water, sanitation, hygiene)"


def test_duplicate_disease_name_is_collapsed():
    assert i18n.translate("Кір (Measles): Прогноз 2027–2035 за сценаріями").startswith(
        "Measles: Scenario forecast"
    )


def test_untranslated_text_is_an_error():
    with pytest.raises(ValueError):
        i18n.translate("Невідомий напис")


def test_english_text_passes_through():
    assert i18n.translate("R_eff > 1") == "R_eff > 1"


def test_palette_mapping_is_applied_and_idempotent():
    assert i18n.COLOR_MAP["#e53935"] == i18n.VERMILLION  # red
    assert i18n.COLOR_MAP["#43a047"] == i18n.GREEN
    assert i18n.COLOR_MAP["#1976d2"] == i18n.BLUE
    for target in (i18n.BLUE, i18n.VERMILLION, i18n.GREEN, i18n.ORANGE, i18n.PURPLE):
        assert i18n.COLOR_MAP[target.lower()] == target
    # baseline / ceasefire / escalation scenario colours stay distinct
    scenario = {i18n.COLOR_MAP[c] for c in ("#e53935", "#43a047", "#b71c1c")}
    assert len(scenario) == 3


def test_localizing_twice_changes_nothing_more():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color="#e53935", label="Кір")
    ax.plot([0, 1], [1, 0], color="#43a047", label="Холера")
    ax.legend()
    i18n.localize_figure(fig)
    first = [line.get_color() for line in ax.get_lines()]
    i18n.localize_figure(fig)
    assert [line.get_color() for line in ax.get_lines()] == first
    assert first[0] != first[1]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Measles", "Cholera"]
    plt.close(fig)


def test_heatmap_numbers_are_readable_on_the_new_colour_map():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots()
    ax.imshow(np.array([[0.0, 3.0]]), cmap="RdYlGn_r", vmin=0, vmax=3)
    dark = ax.text(0, 0, "0.0", color="black")
    bright = ax.text(1, 0, "3.0", color="black")
    i18n.localize_figure(fig)
    assert dark.get_color() == "white"  # viridis(0) is dark purple
    assert bright.get_color() == "black"  # viridis(1) is yellow
    plt.close(fig)
