"""
image_codec.py
----------------
Turns a small grayscale image into a wave-modulated signal (the
"message" riding on the EM carrier) and simulates what a receiver's
antenna/sensors actually pick up after the signal has travelled
through the channel: distance-based attenuation, bandwidth-limited
crosstalk between adjacent samples, and sensor noise.

Encoding scheme (amplitude modulation, one pixel per time slot):
    amplitude_i = pixel_intensity_i   (0..1)
These amplitudes modulate a carrier wave and are "transmitted" one
after another, pixel by pixel, while the machine keeps moving -- so
each pixel is sent from a very slightly different distance.
"""

import numpy as np


def inverse_square_attenuation(amplitudes, distances_m, reference_distance):
    """Apply inverse-square distance attenuation relative to a reference."""
    distances = np.asarray(distances_m, dtype=float)
    reference_distance = float(reference_distance)
    safe_distances = np.maximum(distances, np.finfo(float).tiny)
    return np.asarray(amplitudes) * (reference_distance / safe_distances) ** 2


def generate_synthetic_image(size, rng, kind=None):
    """
    Produce a size x size grayscale image (values 0..1) made of simple
    geometric patterns, giving unlimited "ground truth" images to
    train/test the decoder on without needing a real dataset.
    """
    kinds = ["gradient", "stripes", "circle", "checkerboard"]
    kind = kind or rng.choice(kinds)
    y, x = np.mgrid[0:size, 0:size] / size

    if kind == "gradient":
        img = (x + y) / 2
    elif kind == "stripes":
        img = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * x)
    elif kind == "circle":
        cx, cy = rng.uniform(0.3, 0.7, 2)
        r = rng.uniform(0.15, 0.35)
        img = ((x - cx) ** 2 + (y - cy) ** 2 < r ** 2).astype(float)
    else:  # checkerboard
        n = rng.integers(2, 5)
        img = ((np.floor(x * n) + np.floor(y * n)) % 2).astype(float)

    return img.astype(float)


def encode_image_to_amplitudes(image):
    """Flatten the image into the sequence of transmitted amplitudes."""
    return image.flatten()


def transmit_and_receive(amplitudes, distances_m, rng,
                          isi_side_weight=0.15, noise_std=0.03):
    """
    Simulate the channel between emitter and receiver:
      1. inverse-square attenuation relative to the distance at the
         start of transmission (the machine keeps moving while it
         "paints" the image one pixel at a time, so later pixels arrive
         a bit weaker);
      2. inter-symbol interference (ISI): a bandwidth-limited receiver
         can't fully separate adjacent samples, so each received value
         leaks a bit into its neighbours;
      3. additive sensor/thermal noise.
    Returns the raw received amplitudes the antenna's sensors measure.
    """
    reference_distance = float(np.asarray(distances_m).flat[0])
    attenuated = inverse_square_attenuation(amplitudes, distances_m,
                                             reference_distance=reference_distance)

    center_weight = 1.0 - 2 * isi_side_weight
    kernel = np.array([isi_side_weight, center_weight, isi_side_weight])
    smeared = np.convolve(attenuated, kernel, mode="same")

    noise = rng.normal(0, noise_std, size=smeared.shape)
    return smeared + noise


def make_decoder_features(received, distances_m):
    """
    Per-pixel feature vector for the ML decoder: the received sample
    itself, its left/right neighbours (ISI mixed them together), and
    the known distance at that instant (telemetry the receiving station
    would have from tracking the machine). Edge pixels are zero-padded.
    """
    left = np.roll(received, 1)
    left[0] = 0.0
    right = np.roll(received, -1)
    right[-1] = 0.0
    dist_norm = np.asarray(distances_m, dtype=float) / (np.max(distances_m) + 1e-9)
    return np.column_stack([left, received, right, dist_norm])