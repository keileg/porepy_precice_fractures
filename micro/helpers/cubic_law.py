# Different cubic-law averaging methods. Return transmissivities in m^3.

import numpy as np


def _mean(a, axis=None, method="arithmetic"):
    if method == "arithmetic":
        return np.mean(a, axis=axis)
    if method == "harmonic":
        return 1.0 / np.mean(1.0 / a, axis=axis)


def cubic_law_flux(pressure_gradient, top, bottom, method="T_harmonic_arithmetic"):
    b = np.asarray(top, dtype=float) - np.asarray(bottom, dtype=float)
    T = b**3 / 12.0
    methods = {
        "aperture_arithmetic": float(_mean(b, method="arithmetic") ** 3 / 12),
        "aperture_harmonic": float(_mean(b, method="harmonic") ** 3 / 12),
        "aperture_harmonic_arithmetic": float(
            (_mean(_mean(b, axis=0, method="harmonic"), method="arithmetic")) ** 3
            / 12.0
        ),
        "T_arithmetic": float(_mean(T, method="arithmetic")),
        "T_harmonic": float(_mean(T, method="harmonic")),
        "T_harmonic_arithmetic": float(
            _mean(_mean(T, axis=0, method="harmonic"), method="arithmetic")
        ),
    }
    print("mean from different methods:", methods)
    return pressure_gradient * methods[method] / 1e-3
