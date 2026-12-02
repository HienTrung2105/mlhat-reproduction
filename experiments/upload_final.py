"""Publish already measured Final runs to the team's existing public W&B project."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import time
from urllib.request import Request, urlopen

from experiments.exp2_evidence import PROJECT, TEAM, digest_file
from experiments.exp2_upload import existing_run


API_URL = "https://api.forge.coreweave.com"
PROJECT_URL = f"https://forge.coreweave.com/wandb/{TEAM}/{PROJECT}"
PLOTS = {"FINAL-01": "final01-threshold.png", "FINAL-02": "final02-label-drift.png"}
TAG = "final-empirics"


def public_project(run_id: str | None = None) -> dict:
    """Fetch project access and optional run metadata with no API key or cookies."""
    fragment = ""
    if run_id is not None:
        fragment = (
            f"run(name:{json.dumps(run_id)})"
            "{ name state tags config summaryMetrics files(first:40){edges{node{name url}}} }"
        )
    query = "{project(name:%s,entityName:%s){name access %s}}" % (
        json.dumps(PROJECT), json.dumps(TEAM), fragment,
    )
    request = Request(
        f"{API_URL}/graphql", data=json.dumps({"query": query}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if payload.get("errors") or not payload.get("data", {}).get("project"):
        raise RuntimeError(f"Public project query failed: {payload.get('errors')}")
    return payload["data"]["project"]


def measurement_series(record: dict) -> list[dict]:
    """Return ordered curves saved by the experiment runner."""
    evidence = record["evidence"]
    if record["experiment"] == "FINAL-02":
        return evidence["loss_series"]
    rows = {}
    for source, metric in (("rolling_f1", "rolling_example_f1"), ("faded_f1", "faded_example_f1")):
        for point in evidence[source]:
            step = point["sample_index"]
            rows.setdefault(step, {"sample_index": step})[metric] = point["example_f1"]
    return [rows[step] for step in sorted(rows)]


def verify_public(run_id: str, record: dict, digest: str) -> None:
    """Compare the finished public run and its figure against the local measurement."""
    project = public_project(run_id)
    remote = project.get("run")
    if not remote or remote["state"] != "finished":
        raise RuntimeError(f"Run not yet finished in the public project: {run_id}")
    if TAG not in remote["tags"]:
        raise ValueError(f"Missing {TAG} on {run_id}")
    config = json.loads(remote["config"])
    config = {key: field.get("value") if isinstance(field, dict) else field for key, field in config.items()}
    for key in ("experiment", "seed", "dataset_source", "config", "model_config"):
        if config[key] != record[key]:
            raise ValueError(f"Public {run_id} config differs at {key}")
    if config["measurement_sha256"] != digest:
        raise ValueError(f"Public {run_id} measurement SHA-256 differs")
    summary = json.loads(remote["summaryMetrics"])
    for key, expected in record["summary"].items():
        # W&B omits null summary values, including delay when no alarm occurs.
        actual = summary.get(key)
        equal = (
            isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
            if type(expected) in (int, float) else actual == expected
        )
        if not equal:
            raise ValueError(f"Public {run_id} summary differs at {key}")
    files = [row["node"] for row in remote["files"]["edges"]]
    # An unauthenticated GraphQL response alone does not verify that media loads.
    image = next((file for file in files if file["name"].startswith("media/images/batch_plot") and file["name"].endswith(".png")), None)
    if image is None:
        raise RuntimeError(f"Public batch plot not indexed yet: {run_id}")
    with urlopen(image["url"], timeout=30) as response:
        if response.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid public plot for {run_id}")


def main() -> None:
    """Validate twelve local JSON files, sync them without training, and save public URLs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/final-batch"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/final-report"))
    parser.add_argument("--plan", action="store_true", help="Check measurement inputs without sending anything")
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str((args.report_dir / "mpl-cache").resolve()))
    from experiments.report_final import load_batch

    threshold, detectors = load_batch(args.input_dir)
    records = threshold + detectors
    report_file = args.report_dir / "summary.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    hashes = {row["measurement_file"]: row["measurement_sha256"] for row in report["measurements"]}
    if len(hashes) != 12 or any(hashes.get(row["measurement_file"]) != row["measurement_sha256"] for row in records):
        raise ValueError("Derived report does not match all twelve raw measurements")
    for filename in PLOTS.values():
        if (args.report_dir / filename).read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid local plot: {filename}")
    if args.plan:
        for record in records:
            print(record["measurement_file"], "final" + record["measurement_sha256"][:16])
        return

    access = public_project()["access"]
    if access not in ("USER_READ", "PUBLIC"):
        raise RuntimeError(f"The existing project did not allow public reading: {access}")
    print(f"Anonymous project access confirmed: {access}", flush=True)
    os.environ["WANDB_BASE_URL"] = API_URL
    scratch = (args.report_dir / "wandb-temp").resolve()
    scratch.mkdir(exist_ok=True)
    tempfile.tempdir = str(scratch)
    import wandb

    api = wandb.Api(overrides={"base_url": API_URL}, timeout=30)
    if not api.api_key:
        parser.error("Log in to the Forge API host in your terminal first")
    settings = wandb.Settings(
        base_url=API_URL, disable_git=True, save_code=False, x_disable_stats=True,
        init_timeout=75, silent=True,
    )
    ledger_path = args.report_dir / "wandb-final-uploads.json"
    ledger = {"entity": TEAM, "project": PROJECT, "project_url": PROJECT_URL, "runs": {}}
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if (ledger["entity"], ledger["project"]) != (TEAM, PROJECT):
        raise ValueError("Upload ledger points to another project")
    for record in records:
        name = record["measurement_file"]
        digest = record["measurement_sha256"]
        measurement = args.input_dir / name
        if digest_file(measurement) != digest:
            raise ValueError(f"Measurement changed after initial validation: {name}")
        run_id = "final" + digest[:16]
        remote_path = f"{TEAM}/{PROJECT}/{run_id}"
        api.flush()
        remote = existing_run(api, remote_path)
        if remote is not None and remote.config.get("measurement_sha256") != digest:
            raise ValueError(f"Run identity conflict: {remote_path}")
        if remote is None or remote.state != "finished" or remote.summary.get("final_upload_complete") is not True:
            logged = set() if remote is None else {
                row["sample_index"] for row in remote.scan_history(keys=["sample_index"])
            }
            metadata = {key: value for key, value in record.items() if key not in ("evidence", "summary")}
            print(f"Uploading {name} ({run_id})", flush=True)
            with wandb.init(
                entity=TEAM, project=PROJECT, id=run_id, resume="allow", mode="online",
                dir=str(args.report_dir.resolve()), name=measurement.stem, group=record["experiment"],
                job_type="upload-completed-measurement", tags=[TAG, record["experiment"]],
                config={**metadata, "logging_mode": "upload_completed_local_measurement",
                        "measurement_runner": "experiments/run_final.py",
                        "report_runner": "experiments/report_final.py"},
                settings=settings,
            ) as run:
                series = measurement_series(record)
                run.define_metric("sample_index")
                metrics = {key for row in series for key in row} - {"sample_index"}
                for key in sorted(metrics):
                    run.define_metric(key, step_metric="sample_index")
                for row in series:
                    if row["sample_index"] not in logged:
                        run.log(row)
                plot = args.report_dir / PLOTS[record["experiment"]]
                run.log({"batch_plot": wandb.Image(str(plot))})
                artifact = wandb.Artifact(f"{run_id}-evidence", type="final-measurement")
                artifact.add_file(str(measurement), name="measurement.json")
                artifact.add_file(str(report_file), name="batch_summary.json")
                artifact.add_file(str(plot), name=plot.name)
                run.log_artifact(artifact).wait()
                run.summary.update({**record["summary"], "final_upload_complete": True})
        for attempt in range(15):
            try:
                verify_public(run_id, record, digest)
                break
            except RuntimeError:
                if attempt == 14:
                    raise
                time.sleep(2)
        ledger["runs"][name] = {
            "id": run_id, "url": f"{PROJECT_URL}/runs/{run_id}", "state": "finished",
            "measurement_sha256": digest, "tags": [TAG, record["experiment"]],
            "public_verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        temporary = ledger_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        temporary.replace(ledger_path)
        print(f"Verified public: {ledger['runs'][name]['url']}", flush=True)


if __name__ == "__main__":
    main()
