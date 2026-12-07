import numpy as np

from pyqmc.method.sample_many import rolling_average


def test_rolling_average_accepts_python_and_numpy_scalars():
    block = {}
    rolling_average(
        block,
        {"python_int": 3, "numpy_float": np.float64(1.5)},
        nsteps=3,
    )
    rolling_average(
        block,
        {"python_int": 6, "numpy_float": np.float64(3.0)},
        nsteps=3,
    )

    assert np.asarray(block["python_int"]).shape == ()
    assert float(block["python_int"]) == 3.0
    assert float(block["numpy_float"]) == 1.5


def test_rolling_average_preserves_array_shape_and_dtype():
    block = {}
    values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    rolling_average(block, {"matrix": values}, nsteps=2)

    assert block["matrix"].shape == values.shape
    assert block["matrix"].dtype == values.dtype
    np.testing.assert_allclose(block["matrix"], values / 2)
