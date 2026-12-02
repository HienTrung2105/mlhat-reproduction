"""Summarize all twelve local Final measurements and render poster-ready plots."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


KAPPAS = (100, 200, 500)
SEEDS = (1, 2, 3)
COLORS = {"ink": "#1B3446", "accent": "#107C76", "muted": "#586B7C", "warm": "#BC572F"}


def load_batch(directory: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the required run identities and reject evidence from another configuration."""
    manifest = json.loads(Path("data/manifests/hyperplane-hf.json").read_text(encoding="utf-8"))
    threshold_runs = []
    detector_runs = []
    jobs = [
        (f"FINAL-01_kappa{kappa}_seed{seed}.json", "FINAL-01", "SynHPGrad",
         f"final01_kappa{kappa}.json", seed, threshold_runs)
        for kappa in KAPPAS for seed in SEEDS
    ]
    jobs.extend(
        (f"FINAL-02_seed{seed}.json", "FINAL-02", "SynHPSud",
         "final02_label_drift.json", seed, detector_runs)
        for seed in SEEDS
    )
    for filename, experiment, dataset, config_file, seed, group in jobs:
        raw = (directory / filename).read_bytes()
        record = json.loads(raw)
        config = json.loads((Path("configs") / config_file).read_text(encoding="utf-8"))
        base = json.loads((Path("configs") / config["base_config"]).read_text(encoding="utf-8"))
        model_config = {**base["mlhat"], "seed_knn": config["seed_knn"]}
        if experiment == "FINAL-01":
            model_config.update(drift_enabled=True, kappa_alt=config["kappa_alt"])
        else:
            model_config.update(drift_enabled=False)
        source = manifest["datasets"][dataset]
        if (
            (record["experiment"], record["dataset"], record["seed"]) != (experiment, dataset, seed)
            or record["config"] != config
            or record["exp02_config"] != base
            or record["model_config"] != model_config
            or record["dataset_source"] != source
            or record["dataset_sha256"] != source["sha256"]
        ):
            raise ValueError(f"{filename} does not match the checked-in protocol")
        if experiment == "FINAL-01" and record["evidence"]["n_samples"] != 50_000:
            raise ValueError(f"{filename} did not finish the full SynHPGrad stream")
        record["measurement_file"] = filename
        record["measurement_sha256"] = hashlib.sha256(raw).hexdigest()
        group.append(record)
    return threshold_runs, detector_runs


def _mean_sd(values: list[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "sd": stdev(values) if len(values) > 1 else None,
    }


def summarize_threshold(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect root outcomes, F1 and per-seed F1 changes relative to kappa 200."""
    by_seed = []
    control_f1 = {
        run["seed"]: run["summary"]["window_example_f1"]
        for run in runs if run["config"]["kappa_alt"] == 200
    }
    for run in runs:
        lifetimes = run["evidence"]["root_lifetimes_in_window"]
        observed = []
        for lifetime in lifetimes:
            opened = lifetime["opened_at"]
            comparison = lifetime["first_comparison"]
            decision = lifetime["decision"]
            observed.append({
                **lifetime,
                "samples_to_comparison": comparison["sample_index"] - opened if comparison else None,
                "samples_to_decision": decision["sample_index"] - opened if decision else None,
            })
        by_seed.append({
            "seed": run["seed"],
            "kappa_alt": run["config"]["kappa_alt"],
            "window_example_f1": run["summary"]["window_example_f1"],
            "stream_example_f1": run["summary"]["stream_example_f1"],
            "whole_stream_root_promotions": run["summary"]["root_promotions"],
            "window_f1_delta_vs_200": run["summary"]["window_example_f1"] - control_f1[run["seed"]],
            "root_lifetimes": observed,
            "measurement_file": run["measurement_file"],
        })
    by_kappa = []
    for kappa in KAPPAS:
        rows = [row for row in by_seed if row["kappa_alt"] == kappa]
        lifetimes = [lifetime for row in rows for lifetime in row["root_lifetimes"]]
        outcomes = [item["decision"]["action"] if item["decision"] else "PENDING" for item in lifetimes]
        by_kappa.append({
            "kappa_alt": kappa,
            "window_example_f1": _mean_sd([row["window_example_f1"] for row in rows]),
            "stream_example_f1": _mean_sd([row["stream_example_f1"] for row in rows]),
            "window_f1_delta_vs_200": _mean_sd([row["window_f1_delta_vs_200"] for row in rows]),
            "samples_to_comparison": _mean_sd([
                item["samples_to_comparison"] for item in lifetimes if item["samples_to_comparison"] is not None
            ]),
            "samples_to_decision": _mean_sd([
                item["samples_to_decision"] for item in lifetimes if item["samples_to_decision"] is not None
            ]),
            "runs_with_root_alternate": sum(bool(row["root_lifetimes"]) for row in rows),
            "root_outcomes_in_window": {
                action: outcomes.count(action)
                for action in ("DISCARD_BACKGROUND", "PROMOTE_BACKGROUND", "PENDING")
            },
            "whole_stream_root_promotions": sum(row["whole_stream_root_promotions"] for row in rows),
        })
    return {"analysis_window": runs[0]["config"]["analysis_window"], "by_kappa": by_kappa, "by_seed": by_seed}


def summarize_detectors(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect warning delays, misses, control warnings and matched loss changes."""
    by_seed = []
    for run in runs:
        reports = run["evidence"]["detectors"]
        hamming_delay = reports["flip/hamming"]["delay"]
        target_delay = reports["flip/target"]["delay"]
        by_seed.append({
            "seed": run["seed"],
            "detectors": reports,
            "hamming_minus_target_delay": (
                hamming_delay - target_delay if hamming_delay is not None and target_delay is not None else None
            ),
            "post_hamming_delta": run["summary"]["post_hamming_delta"],
            "post_target_delta": run["summary"]["post_target_delta"],
            "measurement_file": run["measurement_file"],
        })
    metrics = {}
    for metric in ("hamming", "target"):
        flip = [row["detectors"][f"flip/{metric}"] for row in by_seed]
        control = [row["detectors"][f"control/{metric}"] for row in by_seed]
        metrics[metric] = {
            "delay": _mean_sd([row["delay"] for row in flip if row["delay"] is not None]),
            "misses": sum(row["missed"] for row in flip),
            "control_alarms": sum(row["alarms_after_marker"] for row in control),
            "post_loss_delta": _mean_sd([row[f"post_{metric}_delta"] for row in by_seed]),
        }
    return {
        "drift_start": runs[0]["config"]["drift_start"],
        "stream_end": runs[0]["config"]["stream_end"],
        "by_metric": metrics,
        "paired_delay_difference": _mean_sd([
            row["hamming_minus_target_delay"] for row in by_seed if row["hamming_minus_target_delay"] is not None
        ]),
        "by_seed": by_seed,
    }


def _style_axis(axis: plt.Axes, grid: str) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis=grid, color="#E3EAF0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=3, color=COLORS["muted"], labelcolor=COLORS["ink"])


def plot_threshold(summary: dict[str, Any], destination: Path) -> None:
    """Plot root alternate lifetimes and paired seed F1 by threshold."""
    figure, (timeline, quality) = plt.subplots(
        1, 2, figsize=(11.7, 5.4), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]},
    )
    rows = summary["by_seed"]
    start, end = summary["analysis_window"]
    events = {
        "DISCARD_BACKGROUND": ("x", COLORS["warm"]),
        "PROMOTE_BACKGROUND": ("D", COLORS["accent"]),
        "PENDING": (">", COLORS["muted"]),
    }
    timeline.axvline(start - 1, color=COLORS["muted"], linestyle=":", linewidth=1.2)
    for position, row in enumerate(rows):
        if position in (3, 6):
            timeline.axhline(position - 0.5, color="#CCD7DF", linewidth=1)
        for lifetime in row["root_lifetimes"]:
            opened = lifetime["opened_at"]
            comparison = lifetime["first_comparison"]
            decision = lifetime["decision"]
            finish = decision["sample_index"] if decision else end
            marker, color = events[decision["action"] if decision else "PENDING"]
            timeline.hlines(position, opened, finish, color="#A9BCC9", linewidth=2)
            timeline.plot(opened, position, "o", markerfacecolor="white", markeredgecolor=COLORS["ink"])
            if comparison:
                timeline.plot(comparison["sample_index"], position, "^", color=COLORS["ink"], markersize=6)
            timeline.plot(finish, position, marker, color=color, markersize=7)
        if not row["root_lifetimes"]:
            timeline.text(start + 30, position, "No active alternate", va="center", fontsize=8)
    timeline.set_yticks(range(len(rows)), [f"{row['kappa_alt']}  /  seed {row['seed']}" for row in rows])
    timeline.invert_yaxis()
    first_sample = min([start - 1] + [item["opened_at"] for row in rows for item in row["root_lifetimes"]])
    timeline.set_xlim(first_sample - 75, end + 70)
    timeline.set(title="A  Root alternate events", xlabel="Stream sample")
    legend = [
        Line2D([], [], color=COLORS["ink"], marker="o", markerfacecolor="white", linestyle="none", label="Opened"),
        Line2D([], [], color=COLORS["ink"], marker="^", linestyle="none", label="First comparison"),
    ]
    legend.extend(
        Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
        for (action, (marker, color)), label in zip(events.items(), ("Discarded", "Promoted", "Pending"))
        if any((item["decision"]["action"] if item["decision"] else "PENDING") == action
               for row in rows for item in row["root_lifetimes"])
    )
    timeline.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, frameon=False)
    group = summary["by_kappa"]
    for seed in SEEDS:
        quality.plot(
            KAPPAS, [row["window_example_f1"] for row in rows if row["seed"] == seed],
            "o-", linewidth=1.1, markersize=4, alpha=0.55, color=COLORS["muted"],
            label="Paired seed" if seed == SEEDS[0] else None,
        )
    quality.errorbar(
        KAPPAS, [row["window_example_f1"]["mean"] for row in group],
        yerr=[row["window_example_f1"]["sd"] for row in group], fmt="o-", capsize=4,
        linewidth=2.1, color=COLORS["accent"], label="Mean ± sample SD",
    )
    quality.set_xticks(KAPPAS)
    quality.set(title="B  Example F1, samples 25,001–27,000", xlabel="Alternate threshold κ", ylabel="Example F1")
    quality.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    _style_axis(timeline, "x")
    _style_axis(quality, "y")
    figure.suptitle("SynHPGrad  /  MLHAT alternate threshold", fontsize=15, fontweight="bold", color=COLORS["ink"])
    figure.savefig(destination, dpi=260, facecolor="white")
    plt.close(figure)


def plot_detectors(runs: list[dict[str, Any]], summary: dict[str, Any], destination: Path) -> None:
    """Plot mean signal and matched warning delays, with annotations for misses."""
    figure = plt.figure(figsize=(11.7, 6.0), layout="constrained")
    layout = figure.add_gridspec(2, 2, width_ratios=[1.15, 1])
    signals = [figure.add_subplot(layout[0, 0]), figure.add_subplot(layout[1, 0])]
    delays = figure.add_subplot(layout[:, 1])
    marker = summary["drift_start"]
    samples = [point["sample_index"] for point in runs[0]["evidence"]["loss_series"]]
    for axis, metric, title in zip(signals, ("target", "hamming"), ("A  Target-label error", "B  Hamming loss")):
        for condition, label, color in (
            ("control", "Labels unchanged", COLORS["muted"]), ("flip", "class0 flipped", COLORS["accent"]),
        ):
            values = np.array([
                [point[f"{condition}/{metric}"] for point in run["evidence"]["loss_series"]] for run in runs
            ])
            average = values.mean(axis=0)
            error = values.std(axis=0, ddof=1)
            axis.plot(samples, average, label=label, color=color, linewidth=2)
            axis.fill_between(samples, average - error, average + error, color=color, alpha=0.15)
        for row in summary["by_seed"]:
            warning = row["detectors"][f"flip/{metric}"]["first_alarm_after_marker"]
            if warning is not None:
                axis.plot(warning, 0.06, "|", transform=axis.get_xaxis_transform(),
                          color=COLORS["warm"], markersize=8)
        axis.axvline(marker, linestyle=":", color=COLORS["ink"], linewidth=1.4)
        axis.set(title=title, ylabel="Mean error")
        _style_axis(axis, "y")
    handles, _ = signals[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=COLORS["ink"], linestyle=":", label=f"Flip at sample {marker:,}"))
    signals[0].legend(handles=handles, frameon=False, loc="upper left", fontsize=8)
    signals[1].set_xlabel("Stream sample (250-sample blocks)")
    delays.axvline(0, color="#CCD7DF", linewidth=1)
    observed = []
    for row in summary["by_seed"]:
        position = row["seed"]
        for metric, offset, color in (
            ("target", -0.15, COLORS["accent"]),
            ("hamming", 0.15, COLORS["warm"]),
        ):
            delay = row["detectors"][f"flip/{metric}"]["delay"]
            if delay is None:
                delays.text(0.03, position + offset, "Missed", transform=delays.get_yaxis_transform(),
                            va="center", color=color, fontsize=9)
                continue
            observed.append(delay)
            delays.plot(delay, position + offset, "o", color=color, markersize=7)
            delays.annotate(str(delay), (delay, position + offset), xytext=(7, 0),
                            textcoords="offset points", va="center", color=color, fontsize=9)
    delays.set_xlim(-max(observed, default=10) * 0.08, max(observed, default=10) * 1.24 + 5)
    delays.set_yticks(SEEDS, [f"Seed {seed}" for seed in SEEDS])
    delays.set_ylim(3.55, 0.45)
    delays.set(title="C  First warning after the flip", xlabel="Detection delay (samples)")
    delays.legend(handles=[
        Line2D([], [], color=COLORS["accent"], marker="o", linestyle="none", label="Target-label error"),
        Line2D([], [], color=COLORS["warm"], marker="o", linestyle="none", label="Hamming loss"),
    ], loc="lower right", frameon=False)
    _style_axis(delays, "x")
    figure.suptitle("SynHPSud  /  ADWIN response to one changed label", fontsize=15, fontweight="bold", color=COLORS["ink"])
    figure.savefig(destination, dpi=260, facecolor="white")
    plt.close(figure)


def main() -> None:
    """Write an audited summary and two figures without changing measurement files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/final-batch"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/final-report"))
    args = parser.parse_args()
    threshold, detectors = load_batch(args.input_dir)
    threshold_summary = summarize_threshold(threshold)
    detector_summary = summarize_detectors(detectors)
    measurements = [
        {key: run[key] for key in (
            "measurement_file", "measurement_sha256", "git_commit", "git_dirty", "duration_seconds_excluding_download",
        )}
        for run in threshold + detectors
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_threshold(threshold_summary, args.output_dir / "final01-threshold.png")
    plot_detectors(detectors, detector_summary, args.output_dir / "final02-label-drift.png")
    payload = {"FINAL-01": threshold_summary, "FINAL-02": detector_summary, "measurements": measurements}
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Validated {len(measurements)} measurements and wrote summary and plots to {args.output_dir}")


if __name__ == "__main__":
    main()
