import ast
import importlib
from pathlib import Path

import pytest

import epimodel
from epimodel import cli


@pytest.mark.parametrize("name", list(cli.COMMANDS))
def test_every_command_has_a_main(name):
    module = importlib.import_module(cli.COMMANDS[name][0])
    assert callable(module.main)


def test_pipeline_order_covers_known_commands():
    assert set(cli.PIPELINE) <= set(cli.COMMANDS)


COMPUTE_MODULES = ["params.py", "scenarios.py", "seir.py", "paths.py", "ml/*.py"]
FORBIDDEN = ("matplotlib", "seaborn", "epimodel.plotting", "epimodel.pipelines")


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""


def test_compute_layers_do_not_import_plotting_or_orchestration():
    root = Path(epimodel.__file__).parent
    files = [f for pattern in COMPUTE_MODULES for f in root.glob(pattern)]
    assert len(files) >= 7  # guard against the glob silently matching nothing
    offenders = {
        str(f.relative_to(root)): bad
        for f in files
        if (bad := [m for m in _imports(f) if m.startswith(FORBIDDEN)])
    }
    assert offenders == {}
