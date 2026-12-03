"""
particle_emission.py
---------------------
Models the stream of particles released by the travelling machine, and
trains a small ML regressor that predicts the number of particles
released in a short time window from observable flight parameters
(speed, altitude, sampling-window length).

Physical assumption: particle release is a Poisson process whose rate
depends on the machine's instantaneous speed (faster travel -> more
particles shed per second) and decays with altitude (thinner medium).
This is a MODEL, not a measurement -- there is no universal physical
law for "particles released by a travelling machine" since that depends
entirely on the real mechanism (exhaust, ablation, ionisation, ...).
Swap `true_emission_rate` for your own formula if you have a specific
mechanism in mind; everything downstream (the ML model) still works,
because it only ever sees synthetic data generated from this function.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


def true_emission_rate(speed_mps, altitude_m, base_rate=50.0,
                        speed_coeff=2.0, altitude_decay=8000.0):
    """Particles per second, as a function of instantaneous speed and altitude."""
    speed_mps = np.asarray(speed_mps, dtype=float)
    altitude_m = np.asarray(altitude_m, dtype=float)
    return (base_rate + speed_coeff * speed_mps) * np.exp(-altitude_m / altitude_decay)


def simulate_particle_counts(speed_mps, altitude_m, dt, rng):
    """
    Draw an actual (noisy, integer) particle count for a sampling window
    of length dt, from a Poisson distribution around the true rate --
    this is what a real particle counter would report.
    """
    rate = true_emission_rate(speed_mps, altitude_m)
    expected_count = rate * np.asarray(dt, dtype=float)
    return rng.poisson(expected_count)


def build_training_table(n_samples=4000, seed=0):
    rng = np.random.default_rng(seed)
    speed = rng.uniform(5, 300, n_samples)         # m/s
    altitude = rng.uniform(0, 20000, n_samples)    # m
    dt = rng.uniform(0.5, 2.0, n_samples)          # s (sampling window)
    counts = simulate_particle_counts(speed, altitude, dt, rng)

    X = np.column_stack([speed, altitude, dt])
    y = counts
    return X, y


def train_particle_predictor(n_samples=4000, seed=0):
    X, y = build_training_table(n_samples, seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    model = RandomForestRegressor(n_estimators=200, random_state=seed)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    return model, mae


def predict_particles(model, speed_mps, altitude_m, dt):
    X = np.array([[speed_mps, altitude_m, dt]])
    return model.predict(X)[0]