"""
wave_physics.py
----------------
Core physics for the travelling emitter: converts between wavelength,
frequency, period and angular frequency for different EM bands, and
generates oscillation waveforms, Doppler-shifted frequencies, and
distance-based attenuation.

Assumptions (stated explicitly because the original idea was described
at a conceptual level, not a precise spec):
- The "machine/gadget" is treated as a point source moving through the
  medium.
- "Electromagnetic, UV, Radio" are treated as representative bands of
  the EM spectrum (UV and Radio are both part of it), each with its own
  wavelength range. A "visible" band is included too since it ties
  naturally into the imaging step.
- Classical (non-relativistic) Doppler formula is used, valid for
  source speeds << c, which is realistic for any physical "gadget".
- Wave amplitude falls off as 1/distance (so intensity falls as
  1/distance^2 -- the inverse-square law for power spreading outward).
"""

import numpy as np

C = 299_792_458.0  # speed of light, m/s

# Representative wavelength ranges per band, in metres
BANDS = {
    "radio":   (1e-1, 1e2),    # 0.1 m to 100 m
    "uv":      (1e-8, 4e-7),   # 10 nm to 400 nm
    "visible": (4e-7, 7e-7),   # 400 nm to 700 nm
}


def wavelength_to_frequency(wavelength_m):
    return C / np.asarray(wavelength_m, dtype=float)


def frequency_to_wavelength(frequency_hz):
    return C / np.asarray(frequency_hz, dtype=float)


def period_from_frequency(frequency_hz):
    return 1.0 / np.asarray(frequency_hz, dtype=float)


def angular_frequency(frequency_hz):
    return 2 * np.pi * np.asarray(frequency_hz, dtype=float)


def wavenumber(wavelength_m):
    return 2 * np.pi / np.asarray(wavelength_m, dtype=float)


def oscillation(t, wavelength_m, amplitude=1.0, x=0.0, phase=0.0):
    """
    Instantaneous value of a travelling plane wave:
        E(x, t) = A * sin(omega*t - k*x + phase)
    t may be a scalar or a numpy array of time samples.
    """
    f = wavelength_to_frequency(wavelength_m)
    omega = angular_frequency(f)
    k = wavenumber(wavelength_m)
    return amplitude * np.sin(omega * np.asarray(t, dtype=float) - k * x + phase)


def doppler_shifted_frequency(f_emitted, source_velocity_mps, is_approaching=True):
    """
    Classical Doppler shift for an EM wave, valid for v << c.
    source_velocity_mps: radial speed of the source relative to the receiver.
    """
    sign = 1.0 if is_approaching else -1.0
    return f_emitted * (1.0 + sign * source_velocity_mps / C)


def inverse_square_attenuation(amplitude0, distance_m, reference_distance=1.0):
    """
    Amplitude falls as 1/r relative to a reference distance (so power
    falls as 1/r^2). Using a reference close to the actual operating
    distance keeps the numbers in a sane range for simulation --
    this is a *relative* link model, not an absolute transmit-power /
    antenna-gain budget (that would need those extra parameters, which
    your idea didn't specify).
    """
    r = np.maximum(np.asarray(distance_m, dtype=float), 1e-6)
    return np.asarray(amplitude0, dtype=float) * (reference_distance / r)


def band_sample_wavelength(band_name, rng):
    """Draw a random wavelength from a band, log-uniform since bands span orders of magnitude."""
    lo, hi = BANDS[band_name]
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))