"""Run the Final MLHAT experiments on the pinned Hyperplane streams."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray
import river
from river.drift import ADWIN
import scipy
import sklearn

from experiments.exp2_data import load_hyperplane
from experiments.reproduce_exp2 import _commit, _git_dirty, evaluate_stream
from mlhat.drift import DriftAction
from mlhat.tree import MLHATTree, RootDriftObservation


def summarize_root(
    trace: list[RootDriftObservation], start: int, end: int
) -> list[dict[str, Any]]:
    """Group root observations by alternate lifetime and select those meeting the window."""
    lifetimes = []
    for observation in trace:
        if observation.sample_index > end:
            break
        action = observation.action
        row = {**asdict(observation), "action": action.name}
        if action is DriftAction.START_BACKGROUND:
            lifetimes.append({
                "node_id": observation.node_id,
                "opened_at": observation.sample_index,
                "first_comparison": None,
                "decision": None,
            })
            continue
        lifetime = lifetimes[-1]
        if observation.epsilon_alt is not None and lifetime["first_comparison"] is None:
            lifetime["first_comparison"] = row
        if action in (DriftAction.PROMOTE_BACKGROUND, DriftAction.DISCARD_BACKGROUND):
            lifetime["decision"] = row
    return [
        item for item in lifetimes
        if item["decision"] is None or item["decision"]["sample_index"] >= start
    ]


def run_threshold(
    model: MLHATTree,
    X: NDArray[np.float64],
    Y: NDArray[np.int64],
    config: dict[str, Any],
    base: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate the stream and return the root lifetimes and F1 for the configured window."""
    start, end = config["analysis_window"]
    window = base["rolling_f1_window"]
    if not 1 <= start <= end <= len(Y) or (end - start + 1) % window:
        raise ValueError("Analysis window must be a whole number of rolling F1 windows in the stream")
    endpoints = set(range(start + window - 1, end + 1, window))
    if any(endpoint % base["rolling_f1_step"] for endpoint in endpoints):
        raise ValueError("Analysis window must align with the rolling F1 checkpoints")
    result = evaluate_stream(
        model, X, Y, rolling_window=window, rolling_step=base["rolling_f1_step"],
        fading_factor=base["fading_factor"], fading_step=base["fading_step"],
    )
    blocks = [point["example_f1"] for point in result.rolling_f1 if point["sample_index"] in endpoints]
    root_trace = [
        {**asdict(point), "action": point.action.name} for point in model.root_drift_trace
    ]
    root_lifetimes = summarize_root(model.root_drift_trace, start, end)
    evidence = {
        **asdict(result),
        "root_drift_trace": root_trace,
        "root_lifetimes_in_window": root_lifetimes,
    }
    summary = {
        "window_example_f1": float(np.mean(blocks)),
        "stream_example_f1": result.example_f1,
        "hamming_loss": result.hamming_loss,
        "subset_accuracy": result.subset_accuracy,
        "root_lifetimes": len(root_lifetimes),
        "root_promotions": sum(row["action"] == "PROMOTE_BACKGROUND" for row in root_trace),
    }
    rows = {
        point["sample_index"]: {"sample_index": point["sample_index"], "faded_f1": point["example_f1"]}
        for point in result.faded_f1
    }
    for point in result.rolling_f1:
        sample = point["sample_index"]
        rows.setdefault(sample, {"sample_index": sample})["rolling_f1"] = point["example_f1"]
    return {"summary": summary, "evidence": evidence}, [rows[sample] for sample in sorted(rows)]


def monitor_signal(
    signal: NDArray[np.float64] | NDArray[np.bool_], first_sample: int, drift_start: int, *, delta: float
) -> dict[str, Any]:
    """Return rising ADWIN warnings and delay for a one-based stream signal."""
    detector = ADWIN(delta=delta)
    alarms = []
    for sample, value in enumerate(signal, start=first_sample):
        before = detector.estimation if detector.width else None
        detector.update(float(value))
        if detector.drift_detected and before is not None and detector.estimation > before:
            alarms.append(sample)
    post_drift = [sample for sample in alarms if sample >= drift_start]
    first = next(iter(post_drift), None)
    return {
        "alarms": alarms,
        "alarms_after_marker": len(post_drift),
        "first_alarm_after_marker": first,
        "delay": first - drift_start if first is not None else None,
    }


def run_label_drift(
    model: MLHATTree,
    X: NDArray[np.float64],
    Y: NDArray[np.int64],
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Freeze a warm-started model and compare two losses with and without an injected flip."""
    train_end = config["train_end"]
    drift_start = config["drift_start"]
    stream_end = config["stream_end"]
    target_label = config["target_label_index"]
    window = config["signal_window"]
    plot_window = config["plot_window"]
    split = drift_start - train_end - 1
    if not (
        0 < train_end < drift_start <= stream_end <= len(Y)
        and 0 <= target_label < Y.shape[1]
        and 0 < window <= min(split, stream_end - drift_start + 1)
        and plot_window > 0
    ):
        raise ValueError("Invalid training, injection, label or reporting window in FINAL-02 config")

    for x, y in zip(X[:train_end], Y[:train_end], strict=True):
        model.learn_one(x, y)  # learn_one scores the pre-update prediction internally.
    predictions = np.stack([model.predict_one(x) for x in X[train_end:stream_end]])
    observed = Y[train_end:stream_end]
    injected = observed.copy()
    injected[split:, target_label] = 1 - injected[split:, target_label]

    detectors = {}
    series = {}
    for condition, labels in (("control", observed), ("flip", injected)):
        errors = predictions != labels
        for metric, values in (("hamming", errors.mean(axis=1)), ("target", errors[:, target_label])):
            key = f"{condition}/{metric}"
            series[key] = values
            stats = monitor_signal(values, train_end + 1, drift_start, delta=config["adwin_delta"])
            stats["pre_mean_loss"] = float(values[split - window:split].mean())
            stats["post_mean_loss"] = float(values[split:split + window].mean())
            if condition == "flip":
                stats["missed"] = stats["first_alarm_after_marker"] is None
            detectors[key] = stats

    deltas = {
        metric: detectors[f"flip/{metric}"]["post_mean_loss"] - detectors[f"control/{metric}"]["post_mean_loss"]
        for metric in ("hamming", "target")
    }
    if not np.isclose(deltas["hamming"] * Y.shape[1], deltas["target"]):
        raise RuntimeError("Paired losses do not match a single-label flip")
    rows = []
    for start in range(0, len(observed), plot_window):
        stop = min(start + plot_window, len(observed))
        rows.append({
            "sample_index": train_end + stop,
            **{key: float(values[start:stop].mean()) for key, values in series.items()},
        })
    summary = {
        "post_hamming_delta": deltas["hamming"],
        "post_target_delta": deltas["target"],
        **{
            f"{key}/{field}": value
            for key, reports in detectors.items()
            for field, value in reports.items()
            if field != "alarms"
        },
    }
    return {"summary": summary, "evidence": {"detectors": detectors, "loss_series": rows}}, rows


def main() -> None:
    """Resolve the requested config, run one or all seeds, and save auditable evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/hyperplane-hf.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/final"))
    parser.add_argument("--wandb-project", help="Opt in to W&B logging on a clean checkout")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    base = json.loads((args.config.parent / config["base_config"]).read_text(encoding="utf-8"))
    experiment = config["experiment"]
    if experiment not in ("FINAL-01", "FINAL-02"):
        parser.error("config experiment must be FINAL-01 or FINAL-02")
    if args.seed is not None and args.seed not in base["seeds"]:
        parser.error(f"seed must be one of {base['seeds']}")
    dirty = _git_dirty()
    if args.wandb_project:
        if dirty:
            parser.error("commit source and run from a clean checkout before reporting to W&B")
        try:
            import wandb
        except ImportError:
            parser.error('install W&B first: python -m pip install -e ".[tracking]"')
    seeds = [args.seed] if args.seed is not None else base["seeds"]
    suffix = f"_kappa{config['kappa_alt']}" if experiment == "FINAL-01" else ""
    outputs = {seed: args.output_dir / f"{experiment}{suffix}_seed{seed}.json" for seed in seeds}
    for path in outputs.values():
        if path.exists():
            parser.error(f"{path} already exists; choose a fresh output directory")
    dataset = config["dataset"]
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    source = manifest["datasets"][dataset]
    X, Y, checksum = load_hyperplane(dataset, source)
    model_config = {**base["mlhat"], "seed_knn": config["seed_knn"]}
    if experiment == "FINAL-01":
        model_config.update(drift_enabled=True, kappa_alt=config["kappa_alt"])
    else:
        model_config.update(drift_enabled=False)
    metadata = {
        "experiment": experiment,
        "dataset": dataset,
        "dataset_source": source,
        "dataset_sha256": checksum,
        "git_commit": _commit(),
        "git_dirty": dirty,
        "config": config,
        "exp02_config": base,
        "model_config": model_config,
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "numpy": np.__version__, "river": river.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
    }
    for seed, path in outputs.items():
        print(f"Starting {experiment}{suffix} {dataset} seed={seed}", flush=True)
        model = MLHATTree(
            Y.shape[1], X.shape[1], config=model_config, seed=seed,
            record_root_drift=experiment == "FINAL-01",
        )
        start = time.perf_counter()
        if experiment == "FINAL-01":
            result, series = run_threshold(model, X, Y, config, base)
        else:
            result, series = run_label_drift(model, X, Y, config)
        run_config = {**metadata, "seed": seed, "duration_seconds_excluding_download": time.perf_counter() - start}
        record = {**run_config, **result}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"Saved {path}", flush=True)
        if args.wandb_project:
            with wandb.init(
                project=args.wandb_project, name=path.stem, job_type="empirics",
                tags=["final-empirics", experiment], config=run_config,
            ) as run:
                for point in series:
                    run.log(point, step=point["sample_index"])
                run.summary.update(result["summary"])
                artifact = wandb.Artifact(f"{path.stem}-{run.id}", type="final-measurement")
                artifact.add_file(str(path), name="measurement.json")
                run.log_artifact(artifact).wait()
                print(f"W&B run: {run.url}", flush=True)


if __name__ == "__main__":
    main()
