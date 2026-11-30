import importlib

import pytest

from epimodel import cli


@pytest.mark.parametrize("name", list(cli.COMMANDS))
def test_every_command_has_a_main(name):
    module = importlib.import_module(cli.COMMANDS[name][0])
    assert callable(module.main)


def test_pipeline_order_covers_known_commands():
    assert set(cli.PIPELINE) <= set(cli.COMMANDS)


def test_compute_layers_do_not_import_plotting():
    import epimodel.ml.advanced as a
    import epimodel.ml.classical as c
    import epimodel.ml.forecast as f
    import epimodel.seir as s

    for mod in (s, c, a, f):
        assert not hasattr(mod, "plt"), f"{mod.__name__} should not use matplotlib"
