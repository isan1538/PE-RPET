import numpy as np
import scipy.io

from rpet.utils import CylinderWakeData


def test_cylinder_wake_loader(tmp_path):
    n_points, n_times = 5, 4
    path = tmp_path / "tiny_wake.mat"
    scipy.io.savemat(
        path,
        {
            "U_star": np.random.randn(n_points, 2, n_times),
            "p_star": np.random.randn(n_points, n_times),
            "t": np.linspace(0, 1, n_times)[:, None],
            "X_star": np.random.randn(n_points, 2),
        },
    )

    data = CylinderWakeData(str(path), seed=7)
    xyt, uvp = data.get_fixed_training_set(6)
    assert xyt.shape == (6, 3)
    assert uvp.shape == (6, 3)
    snapshot_xyt, snapshot_uvp = data.snapshot(2)
    assert snapshot_xyt.shape == (n_points, 3)
    assert snapshot_uvp.shape == (n_points, 3)
