"""Check the locked comparator results with their saved weights on CPU."""

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def verify_pairing(records, arms, snr, energy):
    expected = list(zip(arms, snr, np.tile(np.arange(400), 24)))
    actual = [(r["arm"], int(r["snr"]), int(r["trial"])) for r in records]
    if len(records) != 9600 or actual != expected:
        raise ValueError("Locked (arm, SNR, trial) identity or order differs")
    np.testing.assert_allclose(
        energy, [float(r["energy"]) for r in records], atol=1e-12, rtol=1e-12
    )


def verify_errors(name, estimate, true_channel, records, field=None):
    error = np.sum(np.abs(estimate - true_channel) ** 2, axis=1)
    archived = np.array([float(row[field or name]) for row in records])
    max_absolute_error = np.max(np.abs(error - archived))
    nmse_delta = 10 * np.log10(error.sum() / archived.sum())
    np.testing.assert_allclose(error, archived, rtol=2e-5, atol=2e-6)
    print(f"{name:>18}   max |error delta| {max_absolute_error:.3g}   "
          f"pooled NMSE delta {nmse_delta:+.3g} dB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Extracted phycom-ofdm-pilot directory")
    args = parser.parse_args()
    archive = args.archive.resolve()
    bench = archive / "benchmark2026"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bench))
    benchmark = importlib.import_module("harmonized")
    residual = importlib.import_module("physics_residual")

    config = json.loads((bench / "training_selection.json").read_text(encoding="utf-8"))
    chosen = {entry["model"]: entry["seed"] for entry in config["chosen"]}
    pilots, channel, snr, arms = benchmark.generate(95528471, 400)
    energy = np.sum(np.abs(channel) ** 2, axis=1)
    core = read_rows(archive / "adaptive_v2_confirmation" / "errors.csv")
    comparator = read_rows(bench / "paired_comparator_errors.csv")
    physics = read_rows(bench / "physics_residual_errors.csv")
    for records in (core, comparator, physics):
        verify_pairing(records, arms, snr, energy)
    print(f"Verified paired keys and energies for {len(core):,} frames", flush=True)

    architectures = {
        "qkd_cnn": benchmark.QKDCNN,
        "mata_cnn": benchmark.MataCNN,
        "mlp": benchmark.MLP,
    }
    for name, architecture in architectures.items():
        model = architecture()
        model.load_state_dict(torch.load(bench / f"{name}_{chosen[name]}.pt",
                                        map_location="cpu", weights_only=True))
        estimate = benchmark.predict(model, benchmark.matrix_features(pilots, snr, name))
        verify_errors(name, estimate, channel, comparator)

    verify_errors("adomp_style", benchmark.domp(pilots, snr, config["domp_threshold"]),
                  channel, comparator)
    verify_errors("student_t", benchmark.student(pilots, snr, config["student_nu"]),
                  channel, comparator)

    features, initial = residual.inputs(pilots, snr)
    model = residual.Model(features.shape[1])
    model.load_state_dict(torch.load(bench / "physics_residual.pt",
                                    map_location="cpu", weights_only=True))
    estimate = residual.predict(model, features, initial)
    verify_errors("physics_residual", estimate, channel, physics, field="error")


if __name__ == "__main__":
    main()
