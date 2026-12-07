import numpy as np
import pytest

from pyqmc.pbc.ewald2d_folx import Ewald2DAdapter


class _FakeEwald:
    def __init__(self, ion_ion):
        self.ion_ion = ion_ion

    def energy(self, configs):
        return np.asarray([1.25]), np.asarray([-2.5]), self.ion_ion


def _adapter(ion_ion):
    adapter = object.__new__(Ewald2DAdapter)
    adapter._latvec_np = np.eye(3)
    adapter._e2d = _FakeEwald(ion_ion)
    return adapter


@pytest.mark.parametrize("ion_ion", [3.75, np.asarray([3.75])])
def test_energy_extracts_single_ion_ion_value_without_array_scalar_conversion(ion_ion):
    energy = _adapter(ion_ion).energy(np.zeros((2, 3)))
    assert energy == (1.25, -2.5, 3.75)
    assert all(isinstance(value, float) for value in energy)


def test_energy_rejects_multiple_ion_ion_values():
    with pytest.raises(ValueError, match="exactly one value"):
        _adapter(np.asarray([3.75, 4.0])).energy(np.zeros((2, 3)))
