"""Verify the archived OFDM runs and regenerate the manuscript result plots."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEY = ["arm", "snr", "trial"]
CELL = ["arm", "snr"]
OLD = [
    "LS", "nominal_LMMSE", "averaged_LMMSE", "independent_EM",
    "hard_MAP", "soft_interval", "old_hybrid", "old_hard",
]
LOCKED_METHODS = [
    *OLD, "adaptive", "adaptive_hard", "adaptive_iid", "oracle", "oracle_actual",
]
COMPARATORS = [
    "adaptive", "independent_EM", "adaptive_iid", "old_hybrid", "qkd_cnn",
    "mata_cnn", "mlp", "adomp_style", "student_t", "physics_residual",
]
TDL_METHODS = [
    "nominal_LMMSE", "averaged_LMMSE", "independent_EM", "old_block",
    "old_hybrid", "adaptive", "adaptive_hard", "adaptive_iid", "oracle",
]
FRACTIONAL_METHODS = [
    "nominal", "independent_em", "student_t", "old_hybrid", "iid_prior", "proposed",
]


def db(power_ratio):
    return 10 * np.log10(power_ratio)


def numeric_equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def check_trial_keys(frame, cells, expected_cells, expected_trials):
    assert not frame.duplicated(cells + ["trial"]).any()
    groups = frame.groupby(cells, sort=False)
    assert len(groups) == expected_cells
    for _, cell in groups:
        np.testing.assert_array_equal(np.sort(cell["trial"]), np.arange(expected_trials))
    assert (frame["energy"] > 0).all()


def power_sums(frame, cells, methods):
    assert np.isfinite(frame[methods].to_numpy()).all()
    assert (frame[methods] >= 0).all().all()
    totals = frame.groupby(cells, sort=False)[["energy", *methods]].sum()
    return db(totals[methods].div(totals["energy"], axis=0))


def check_db_summary(result, summary, cells, methods):
    saved = pd.read_csv(summary).set_index(cells)
    assert len(saved) == len(result) and saved.index.is_unique
    saved = saved.loc[result.index]
    assert saved.index.equals(result.index)
    numeric_equal(result[methods], saved[methods])


def verify_manifests(main):
    checks = {}
    for relative in (
        "locked_adaptive_sha256.txt", "final_code_sha256.txt",
        "external_profile/profile_sha256.txt", "benchmark2026/final_sha256.txt",
    ):
        records = (main / relative).read_text().splitlines()
        for row in records:
            expected, filename = row.split(maxsplit=1)
            actual = hashlib.sha256((main / filename).read_bytes()).hexdigest()
            assert expected == actual, f"{relative}: {filename}"
        checks[relative] = len(records)
    return checks


def replay_channel_energies(main, locked):
    # Use the frozen generator, without constructing any inference bank.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(main))
    import adaptive_v2 as estimator
    import run as simulator

    numeric_equal(estimator.prior.sum(), 1)
    numeric_equal(estimator.ind.sum(), 1)
    numeric_equal(np.exp(estimator.logprior[0]) * 3, 0.4)
    numeric_equal(estimator.A.conj().T @ estimator.A, 16 * np.eye(8))
    fourier = np.exp(-2j * np.pi * np.outer(np.arange(128), np.arange(8)) / 128)
    numeric_equal(fourier.conj().T @ fourier, 128 * np.eye(8))
    assert (estimator.COUNT <= 3).sum() == 697
    assert len(estimator.contiguous) == 136

    replay = []
    for seed, count in ((95528471, 400), (2026123001, 800), (2026123002, 160)):
        simulator.rng = np.random.default_rng(seed)
        records = []
        for snr in (0, 10, 20):
            for arm, width, level, scattered, shifted in estimator.ARMS:
                h, _, _, _ = estimator.generate(
                    arm, width, level, scattered, shifted, count, 10 ** (-snr / 10),
                )
                records.extend(
                    (arm, snr, trial, energy)
                    for trial, energy in enumerate(np.sum(abs(h) ** 2, axis=1))
                )
        partition = pd.DataFrame(records, columns=[*KEY, "energy"])
        check_trial_keys(partition, CELL, 24, count)
        replay.append(partition)
    pd.testing.assert_frame_equal(locked[KEY], replay[0][KEY])
    numeric_equal(locked.energy, replay[0].energy)
    energies = [set(partition.energy) for partition in replay]
    assert not (energies[0] & energies[1] or energies[0] & energies[2] or energies[1] & energies[2])
    return [len(partition) for partition in replay]


def check_development(main):
    sources = (
        ("development", "paired_errors.csv", 15, 450),
        ("hybrid_evaluation", "paired_errors.csv", 18, 600),
        ("adaptive_development", "errors.csv", 24, 180),
        ("adaptive_v2_development", "errors.csv", 24, 180),
    )
    data = []
    for relative, filename, cells, trials in sources:
        directory = main / relative
        frame = pd.read_csv(directory / filename)
        check_trial_keys(frame, CELL, cells, trials)
        methods = [column for column in frame.columns if column not in {*KEY, "energy", "candidates"}]
        summary = power_sums(frame, CELL, methods)
        check_db_summary(summary, directory / "summary.csv", CELL, methods)
        data.append(frame)
    pd.testing.assert_frame_equal(data[2][KEY], data[3][KEY])
    numeric_equal(data[2].energy, data[3].energy)
    return [len(frame) for frame in data]


def check_training_selection(benchmark):
    metadata = json.loads((benchmark / "training_selection.json").read_text())
    for chosen in metadata["chosen"]:
        runs = [run for run in metadata["all_runs"] if run["model"] == chosen["model"]]
        assert {run["seed"] for run in runs} == {901, 907}
        assert chosen == min(runs, key=lambda run: run["best_val_nmse_db"])
        for run in runs:
            assert run["epoch_count"] == len(run["validation_history"])
            numeric_equal(run["best_val_nmse_db"], db(min(run["validation_history"])))
    residual = json.loads((benchmark / "physics_residual_selection.json").read_text())
    assert {run["seed"] for run in residual["runs"]} == {901, 907}
    assert residual["chosen"] == min(residual["runs"], key=lambda run: run["val_mean_cell_db"])
    assert metadata["student_nu"] == 1
    return {
        "learned": [
            {
                key: run[key]
                for key in ("model", "seed", "params", "epoch_count", "train_seconds", "best_val_nmse_db")
            }
            for run in metadata["chosen"]
        ],
        "physics_residual": residual["chosen"],
        "domp_threshold": metadata["domp_threshold"],
        "student_nu": metadata["student_nu"],
    }


def compute_main(main):
    locked = pd.read_csv(main / "adaptive_v2_confirmation/errors.csv")
    check_trial_keys(locked, CELL, 24, 400)
    replay_counts = replay_channel_energies(main, locked)
    locked_summary = power_sums(locked, CELL, LOCKED_METHODS)
    check_db_summary(locked_summary, main / "adaptive_v2_confirmation/summary.csv", CELL, LOCKED_METHODS)

    benchmark = main / "benchmark2026"
    matched = pd.read_csv(benchmark / "paired_comparator_errors.csv")
    physics = pd.read_csv(benchmark / "physics_residual_errors.csv")
    for frame in (matched, physics):
        check_trial_keys(frame, CELL, 24, 400)
        pd.testing.assert_frame_equal(locked[KEY], frame[KEY])
        numeric_equal(locked.energy, frame.energy)
    copied = ["adaptive", "independent_EM", "adaptive_iid", "old_hybrid"]
    numeric_equal(locked[copied], matched[copied])
    adapted_methods = list(matched.columns[4:])
    adapted_summary = power_sums(matched, CELL, adapted_methods)
    check_db_summary(adapted_summary, benchmark / "comparator_summary.csv", CELL, adapted_methods)
    physics_db = power_sums(physics, CELL, ["error"]).rename(columns={"error": "nmse_db"})
    physics_db["adaptive_gain_db"] = physics_db["nmse_db"] - locked_summary["adaptive"]
    check_db_summary(
        physics_db, benchmark / "physics_residual_summary.csv", CELL, list(physics_db.columns),
    )
    matched["physics_residual"] = physics["error"]
    summary = power_sums(matched, CELL, COMPARATORS)
    check_db_summary(summary, benchmark / "extended_comparator_summary.csv", CELL, COMPARATORS)
    nonclean = summary[summary.index.get_level_values("arm") != "clean"]
    clean = summary[summary.index.get_level_values("arm") == "clean"]

    rng = np.random.default_rng(907199)
    bootstrap = []
    for (arm, _), frame in matched.groupby(CELL, sort=False):
        if arm == "clean":
            continue
        counts = frame[COMPARATORS].to_numpy()
        picks = rng.integers(len(frame), size=(2000, len(frame)))
        sums = counts[picks].sum(axis=1)
        bootstrap.append(db(sums / sums[:, [0]]))
    bounds = np.quantile(np.mean(bootstrap, axis=0), [.025, .975], axis=0)
    gain = nonclean.sub(nonclean["adaptive"], axis=0)
    results = pd.DataFrame({
        "mean_nonclean_nmse_db": nonclean.mean(),
        "proposed_gain_db": gain.mean(),
        "ci_low": bounds[0],
        "ci_high": bounds[1],
        "clean_gain_db": clean.sub(clean["adaptive"], axis=0).mean(),
        "nonclean_cells_proposed_better": (gain > 0).sum(),
    })
    saved = pd.read_csv(benchmark / "aggregate_comparison.csv", index_col="method")
    numeric_equal(results, saved.loc[results.index, results.columns])

    original_rng = np.random.default_rng(881019)
    original_bootstrap = []
    for (arm, _), frame in locked.groupby(CELL, sort=False):
        counts = frame[["independent_EM", "adaptive"]].to_numpy()
        picks = original_rng.integers(len(frame), size=(2000, len(frame)))
        sums = counts[picks].sum(axis=1)
        if arm != "clean":
            original_bootstrap.append(db(sums[:, 0] / sums[:, 1]))
    original_em_ci = np.quantile(np.mean(original_bootstrap, axis=0), [.025, .975])

    arm_gains = locked_summary.sub(locked_summary["adaptive"], axis=0)
    arm_gains["cell_best_original"] = arm_gains[OLD].min(axis=1)
    arm_gains = arm_gains.groupby("arm", sort=False).mean()
    exact = pd.read_csv(main / "adaptive_v2_confirmation/exact_reference.csv")
    check_trial_keys(exact.assign(energy=exact["exact_estimate_energy"]), CELL, 24, 6)
    numeric_equal(exact["approx_error"], locked.set_index(KEY).loc[pd.MultiIndex.from_frame(exact[KEY]), "adaptive"])

    candidates = locked["candidates"]
    assert candidates.max() <= 4035 and (candidates % 3 == 0).all()
    full_hypotheses = 3 * 2**16
    cache = pd.read_csv(main / "lazy_cache_benchmark.csv")
    assert cache.n.sum() == 240
    assert (cache.cache_support_count == 4096).all()
    assert (cache.array_bytes == 37_847_040).all()
    cache_bytes = 3 * (16 * 16 * 8 + 8 + 8 * 16 * 8) * 2**16

    metadata = {
        "replay_counts": replay_counts,
        "development_counts": check_development(main),
        "training_selection": check_training_selection(benchmark),
        "original_em_ci": original_em_ci.tolist(),
        "exact_n": len(exact),
        "approx_excess_nmse_db": db(exact.approx_error.sum() / exact.exact_error.sum()),
        "relative_estimate_difference_db": db(exact.difference_energy.sum() / exact.exact_estimate_energy.sum()),
        "candidate_count_mean": candidates.mean(),
        "candidate_count_range": [int(candidates.min()), int(candidates.max())],
        "full_hypotheses": full_hypotheses,
        "candidate_count_saving_pct": 100 * (1 - candidates.mean() / full_hypotheses),
        "lazy_payload_bytes": int(cache.array_bytes.max()),
        "full_payload_bytes": cache_bytes,
        "cache_payload_saving_pct": 100 * (1 - cache.array_bytes.max() / cache_bytes),
        "cache_max_abs_difference": cache.max_absolute_difference.max(),
        "cache_timings": cache.to_dict(orient="records"),
        "confirmation_all_cell_means": locked_summary.mean().to_dict(),
        "confirmation_nonclean_means": locked_summary[
            locked_summary.index.get_level_values("arm") != "clean"
        ].mean().to_dict(),
    }
    return locked_summary, summary, results, arm_gains, metadata


def compute_tdl(main):
    root = main / "tdl_evaluation"
    frame = pd.read_csv(root / "errors.csv")
    cells = ["profile", "snr", "arm"]
    check_trial_keys(frame, cells, 24, 120)
    nmse_cols = ["nmse_" + method for method in TDL_METHODS]
    nmse = power_sums(frame, cells, nmse_cols)
    counts = frame.groupby(cells, sort=False).sum(numeric_only=True)
    ber = pd.DataFrame({
        "ber_" + method: counts["bit_errors_" + method] / (120 * 224)
        for method in TDL_METHODS
    })
    ber_clean = pd.DataFrame({
        "ber_clean_" + method: counts["clean_bit_errors_" + method] / counts["clean_bits"]
        for method in TDL_METHODS
    })
    summary = pd.concat([nmse, ber, ber_clean], axis=1)
    check_db_summary(summary, root / "summary.csv", cells, list(summary.columns))
    summary["gain_best_old"] = summary[nmse_cols[:5]].min(axis=1) - summary.nmse_adaptive
    return summary


def compute_fractional(fractional):
    frame = pd.read_csv(fractional / "paired_errors.csv")
    check_trial_keys(frame, ["case", "snr"], 9, 160)
    summary = power_sums(frame, ["case", "snr"], FRACTIONAL_METHODS)
    summary["gain_best"] = summary[FRACTIONAL_METHODS[:-1]].min(axis=1) - summary.proposed
    check_db_summary(summary, fractional / "summary.csv", ["case", "snr"], list(summary.columns))
    return summary


STYLES = [
    ("#007461", "-", "o"), ("#276197", "--", "s"), ("#9b4d16", "-.", "^"),
    ("#663982", (0, (3, 1, 1, 1)), "D"), ("#555555", ":", "x"),
    ("#9b2434", (0, (5, 2)), "v"),
]


def apply_figure_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "font.size": 10, "axes.titlesize": 10,
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "axes.axisbelow": True, "savefig.facecolor": "white",
        "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.55,
    })


def plot_lines(ax, data, series):
    for (column, label), (color, line, marker) in zip(series, STYLES):
        ax.plot(data.index, data[column], label=label, color=color, linestyle=line,
                marker=marker, linewidth=1.2, markersize=3.5, markeredgewidth=0.7)


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def plot_confirmation(locked, compared, dst):
    labels = {
        "clean": "Clean", "block15": "3 contiguous, 15 dB", "block25": "5 contiguous, 25 dB",
        "scatter25": "3 scattered", "scatter4_25": "4 scattered", "scatter6_18": "6 scattered",
        "hetero4": "4 heterogeneous", "shifted_pdp": "Shifted delay profile",
    }
    data = locked.join(compared.student_t)
    series = [
        ("adaptive", "Mixed support"), ("adaptive_iid", "Independent prior"),
        ("student_t", "Student-t"), ("independent_EM", "Independent EM"),
        ("nominal_LMMSE", "Nominal LMMSE"), ("old_hybrid", "Fixed hybrid"),
    ]
    fig, axs = plt.subplots(2, 4, figsize=(7.05, 3.75), sharex=True, sharey=True)
    for ax, (arm, label) in zip(axs.ravel(), labels.items()):
        plot_lines(ax, data.loc[arm].sort_index(), series)
        ax.set_title(label, pad=4)
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([-20, -10, 0, 10])
    fig.supxlabel("Thermal SNR (dB)", x=.53, y=.12, fontsize=10)
    fig.supylabel("NMSE (dB)", x=.008, fontsize=10)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncols=3,
               frameon=False, bbox_to_anchor=(.53, -.005), columnspacing=1.4)
    fig.subplots_adjust(left=.096, right=.99, bottom=.24, top=.93, wspace=.18, hspace=.27)
    save(fig, dst / "confirmation.pdf")


def plot_gains(results, dst):
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.9), gridspec_kw={"height_ratios": [5, 4]})
    rows = [
        [("adaptive_iid", "Independent prior"), ("student_t", "Student-t"),
         ("physics_residual", "EM residual MLP"), ("independent_EM", "Independent EM"),
         ("old_hybrid", "Fixed hybrid")],
        [("qkd_cnn", "Catak CNN"), ("mata_cnn", "Mata CNN"), ("mlp", "Direct MLP"),
         ("adomp_style", "Yu A-DOMP style")],
    ]
    for ax, group, limits, ticks in zip(axs, rows, [(0, 2), (0, 12.5)], [[0, 1, 2], [0, 4, 8, 12]]):
        indices = np.arange(len(group))
        frame = results.loc[[method for method, _ in group]]
        mean = frame.proposed_gain_db.to_numpy()
        ax.errorbar(mean, indices, xerr=[mean - frame.ci_low, frame.ci_high - mean],
                    fmt="o", color="#007461", capsize=2.6, markersize=4, linewidth=1.15)
        ax.set(yticks=indices, yticklabels=[label for _, label in group], xlim=limits, xticks=ticks)
        ax.invert_yaxis()
        ax.grid(False, axis="y")
    axs[1].set_xlabel("Proposed NMSE gain (dB)")
    fig.subplots_adjust(left=.39, right=.96, bottom=.115, top=.98, hspace=.35)
    save(fig, dst / "paired_gains.pdf")


def plot_tdl(summary, dst):
    labels = {"clean": "Clean", "block4": "4 contiguous", "scatter5": "5 scattered", "hetero4": "4 heterogeneous"}
    fig, axs = plt.subplots(2, 4, figsize=(7.05, 3.9), sharex=True, sharey="row")
    levels = ["A", "B", "C"]
    for j, (arm, title) in enumerate(labels.items()):
        cells = summary.xs(arm, level="arm")
        axs[0, j].set_title(title)
        for row, (metric, scale) in enumerate([("nmse", 1), ("ber", 100)]):
            ax = axs[row, j]
            for m, (method, label) in enumerate([
                ("adaptive", "Mixed support"), ("independent_EM", "Independent EM"), ("old_hybrid", "Fixed hybrid")
            ]):
                color, line, marker = STYLES[[0, 2, 5][m]]
                for s, snr in enumerate((10, 20)):
                    x = np.arange(3) + [-.16, .16][s] + [.045, 0, -.045][m]
                    y = [scale * cells.loc[(profile, snr), f"{metric}_{method}"] for profile in levels]
                    ax.plot(x, y, linewidth=0.85, linestyle=line, marker=marker, markersize=3.2,
                            color=color, markerfacecolor=color if s else "white",
                            label=label if s else None, markeredgewidth=.7)
            ax.set_xticks(np.arange(3), [f"TDL-{profile}" for profile in levels])
            ax.set_xlim(-.35, 2.35)
    axs[0, 0].set_ylabel("NMSE (dB)")
    axs[1, 0].set_ylabel("BER (%)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncols=3,
               frameon=False, bbox_to_anchor=(.53, .015), columnspacing=1.8)
    fig.subplots_adjust(left=.09, right=.99, bottom=.16, top=.91, wspace=.18, hspace=.18)
    save(fig, dst / "tdl.pdf")


def plot_fractional(summary, dst):
    labels = {"single": "One tone", "two": "Two tones", "cluster": "Five-tone cluster"}
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    for (case, label), (color, line, marker) in zip(labels.items(), STYLES):
        data = summary.loc[case].sort_index()
        ax.plot(data.index, -data.gain_best, label=label, color=color, linestyle=line,
                linewidth=1.2, marker=marker, markersize=3.7)
    ax.set(xticks=[0, 10, 20], yticks=[0, .1, .2, .3, .4], ylim=(-.02, .42),
           xlabel="Thermal SNR (dB)", ylabel="NMSE loss (dB)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.19, right=.96, bottom=.23, top=.95)
    save(fig, dst / "fractional.pdf")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="extracted phycom-ofdm-pilot directory")
    cli.add_argument("--fractional", type=Path, help="fractional_audit path if extracted separately")
    cli.add_argument("--figures", type=Path, required=True)
    cli.add_argument("--metrics", type=Path, required=True)
    args = cli.parse_args()
    archive = args.archive.resolve()
    fractional = args.fractional or archive / "fractional_audit"
    args.metrics.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    checks = verify_manifests(archive)
    locked, compared, results, arm_gains, metadata = compute_main(archive)
    tdl = compute_tdl(archive)
    wave = compute_fractional(fractional)
    metadata["manifest_entries_verified"] = checks
    for name, frame in (
        ("locked_cells", locked), ("locked_comparisons", results), ("locked_arm_gains", arm_gains),
        ("tdl_cells", tdl), ("tdl_arms", tdl.groupby("arm", sort=False).mean()),
        ("fractional_cells", wave),
    ):
        frame.to_csv(args.metrics / (name + ".csv"))
    (args.metrics / "audit_metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    apply_figure_style()
    plot_confirmation(locked, compared, args.figures)
    plot_gains(results, args.figures)
    plot_tdl(tdl, args.figures)
    plot_fractional(wave, args.figures)
    print(f"Audited {sum(checks.values())} manifest entries and {metadata['replay_counts'][0]:,} locked frames.")
    print("All source summaries agreed at an absolute and relative tolerance of 1e-12.")


if __name__ == "__main__":
    main()
