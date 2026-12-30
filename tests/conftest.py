import numpy as np
import pytest

from limblight.opacity import SPECIES, Opacities, layer_pressures


@pytest.fixture(scope="session")
def grey():
    """Opacities where water absorbs equally at every wavelength, so answers are known exactly."""
    wl, t, p = np.geomspace(0.6, 5.35, 2192), np.array([100.0, 1000.0, 3000.0]), layer_pressures(400)
    logs = np.full((len(SPECIES), t.size, p.size, wl.size), np.log(1e-50), np.float32)
    logs[SPECIES.index("H2O")] = np.log(1e-25)
    zero = np.zeros((t.size, wl.size))
    return Opacities(wl, t, p, logs, zero, zero, zero)
