"""
ml_decoder.py
---------------
Trains and applies the ML model that reconstructs an image from what
the antenna's receptors/sensors actually measured (noisy, smeared
amplitudes) -- the "decode the waves back into an image" step.

A small neural network (MLPRegressor) is trained on many synthetic
(image -> transmit -> receive) pairs so it learns to undo the channel
distortion -- the same role a demodulator/equaliser plays in a real
receiver, except here it is learned from examples instead of hand
designed.
"""

import numpy as np
import importlib
import sys
from pathlib import Path
from sklearn.neural_network import MLPRegressor

# Ensure the decoder can locate its companion module when run directly,
# including when the working directory is different from this file's folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
_image_codec = importlib.import_module("image_codec")
generate_synthetic_image = _image_codec.generate_synthetic_image
encode_image_to_amplitudes = _image_codec.encode_image_to_amplitudes
transmit_and_receive = _image_codec.transmit_and_receive
make_decoder_features = _image_codec.make_decoder_features


def make_distance_profile(n_samples, rng, base_distance=None, speed=None, dt=0.01):
    """
    Distance from emitter to receiver at the moment each pixel/sample
    was sent, assuming the machine moves roughly radially during the
    short burst needed to send one image. base_distance/speed are
    randomised per call when not given, so the decoder sees varied
    conditions during training.
    """
    if base_distance is None:
        base_distance = rng.uniform(300.0, 800.0)
    if speed is None:
        speed = rng.uniform(10.0, 80.0)
    t = np.arange(n_samples) * dt
    return base_distance + speed * t


def build_decoder_dataset(image_size=16, n_images=150, seed=1):
    rng = np.random.default_rng(seed)
    n_pixels = image_size * image_size

    X_all, y_all = [], []
    for _ in range(n_images):
        image = generate_synthetic_image(image_size, rng)
        true_amplitudes = encode_image_to_amplitudes(image)
        distances = make_distance_profile(n_pixels, rng)
        received = transmit_and_receive(true_amplitudes, distances, rng)
        features = make_decoder_features(received, distances)

        X_all.append(features)
        y_all.append(true_amplitudes)

    return np.vstack(X_all), np.concatenate(y_all)


def train_image_decoder(image_size=16, n_images=150, seed=1):
    X, y = build_decoder_dataset(image_size, n_images, seed)
    model = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=500,
        early_stopping=True,
        random_state=seed,
    )
    model.fit(X, y)
    return model


def decode_image(model, received, distances_m, image_size):
    features = make_decoder_features(received, distances_m)
    flat = np.clip(model.predict(features), 0.0, 1.0)
    return flat.reshape(image_size, image_size)