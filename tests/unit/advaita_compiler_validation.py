import pathlib
import sys

import pytest
import torch.nn as nn

pytest.importorskip("aihwkit")
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))
from advaita_compiler import convert_to_analog  # noqa: E402


@pytest.fixture
def model():
    return nn.Sequential(nn.Linear(4, 2))


@pytest.mark.parametrize("kwargs", [
    {"adc_bits": 0},
    {"dac_bits": 17},
    {"noise_level": -0.1},
    {"max_tile_size": 0},
    {"noise_model": "unknown"},
])
def test_compiler_rejects_invalid_configuration(model, kwargs):
    with pytest.raises(ValueError):
        convert_to_analog(model, **kwargs)


def test_compiler_rejects_non_module():
    with pytest.raises(TypeError):
        convert_to_analog("not a model")


def test_stats_label_energy_as_simulated(model):
    compiled = convert_to_analog(model)
    assert compiled.stats["compiler_version"] == "1.0.1"
    assert compiled.stats["projected_energy_savings_tier"] == "SIMULATED"
    assert "not measured from silicon" in compiled.stats["projected_energy_savings_basis"]
