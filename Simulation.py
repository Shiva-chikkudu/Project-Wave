"""
simulate_mission.py
----------------------
End-to-end demo tying every piece together:

  1. Define the travelling "machine" and compute the wave properties
     (wavelength, frequency, period, oscillation) of the Radio and UV
     signals it emits while moving.
  2. Use a trained ML model to predict how many particles it releases
     into the surrounding medium.
  3. Encode a test image into an amplitude-modulated signal and run it
     through the channel (attenuation + ISI + noise) to get what the
     receiving antenna's sensors actually measure.
  4. Train an ML decoder and use it to reconstruct the image from those
     noisy measurements, and compare it to the original.

Run with:   python simulate_mission.py
Produces:   mission_report.png  (and this console summary)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib import import_module
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
wp = import_module("wave_physics")
particle_emission = import_module("particle_emission")
train_particle_predictor = particle_emission.train_particle_predictor
predict_particles = particle_emission.predict_particles
true_emission_rate = particle_emission.true_emission_rate
image_codec = import_module("image_codec")
generate_synthetic_image = image_codec.generate_synthetic_image
encode_image_to_amplitudes = image_codec.encode_image_to_amplitudes
transmit_and_receive = image_codec.transmit_and_receive
ml_decoder = import_module("ml_decoder")
train_image_decoder = ml_decoder.train_image_decoder
decode_image = ml_decoder.decode_image
make_distance_profile = ml_decoder.make_distance_profile


def describe_wave(band_name, rng):
    wavelength = wp.band_sample_wavelength(band_name, rng)
    freq = wp.wavelength_to_frequency(wavelength)
    period = wp.period_from_frequency(freq)
    omega = wp.angular_frequency(freq)
    print(f"[{band_name.upper()}] wavelength={wavelength:.3e} m | "
          f"frequency={freq:.3e} Hz | period={period:.3e} s | "
          f"angular frequency={omega:.3e} rad/s")
    return wavelength, freq, period, omega


def main():
    rng = np.random.default_rng(42)

    print("=" * 70)
    print("STEP 1: Wave properties of the signals emitted while travelling")
    print("=" * 70)
    radio_w, radio_f, radio_T, radio_omega = describe_wave("radio", rng)
    uv_w, uv_f, uv_T, uv_omega = describe_wave("uv", rng)

    periods = np.linspace(0, 3, 1000)  # x-axis in "number of oscillation periods"
    radio_wave = wp.oscillation(periods * radio_T, radio_w)
    uv_wave = wp.oscillation(periods * uv_T, uv_w)

    print("\n" + "=" * 70)
    print("STEP 2: Predicting particle release with a trained ML model")
    print("=" * 70)
    particle_model, mae = train_particle_predictor()
    print(f"RandomForest particle-count model trained "
          f"(mean absolute error on held-out data: {mae:.2f} particles)")

    speed, altitude, dt = 120.0, 8000.0, 1.0
    predicted = predict_particles(particle_model, speed, altitude, dt)
    physical = true_emission_rate(speed, altitude) * dt
    print(f"At speed={speed:.0f} m/s, altitude={altitude:.0f} m: "
          f"ML-predicted particles in {dt:.1f}s = {predicted:.1f} "
          f"(underlying model rate: {physical:.1f})")

    print("\n" + "=" * 70)
    print("STEP 3 & 4: Transmitting an image and decoding it back with ML")
    print("=" * 70)
    image_size = 16
    true_image = generate_synthetic_image(image_size, rng, kind="circle")
    amplitudes = encode_image_to_amplitudes(true_image)
    distances = make_distance_profile(len(amplitudes), rng)
    received = transmit_and_receive(amplitudes, distances, rng)

    print("Training ML image decoder on synthetic transmit/receive pairs...")
    decoder_model = train_image_decoder(image_size=image_size)
    reconstructed = decode_image(decoder_model, received, distances, image_size)

    rmse = np.sqrt(np.mean((reconstructed - true_image) ** 2))
    print(f"Reconstruction RMSE vs. ground-truth image: {rmse:.4f}")

    # ---- Figures ----
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    axes[0, 0].plot(periods, radio_wave)
    axes[0, 0].set_title(f"Radio oscillation (\u03bb={radio_w:.2f} m, T={radio_T:.2e} s)")
    axes[0, 0].set_xlabel("time (number of periods)")
    axes[0, 0].set_ylabel("amplitude")

    axes[0, 1].plot(periods, uv_wave, color="purple")
    axes[0, 1].set_title(f"UV oscillation (\u03bb={uv_w*1e9:.1f} nm, T={uv_T:.2e} s)")
    axes[0, 1].set_xlabel("time (number of periods)")
    axes[0, 1].set_ylabel("amplitude")

    axes[0, 2].plot(distances)
    axes[0, 2].set_title("Emitter distance while 'painting' the image")
    axes[0, 2].set_xlabel("sample index (pixel order)")
    axes[0, 2].set_ylabel("distance (m)")

    axes[1, 0].imshow(true_image, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("Original image")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(received.reshape(image_size, image_size), cmap="gray")
    axes[1, 1].set_title("Raw sensor reading (noisy + smeared)")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(reconstructed, cmap="gray", vmin=0, vmax=1)
    axes[1, 2].set_title(f"ML-decoded image (RMSE={rmse:.3f})")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig("mission_report.png", dpi=150)
    print("\nSaved figure: mission_report.png")


if __name__ == "__main__":
    main()