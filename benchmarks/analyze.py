"""Recompute stage 01 tables and figures from saved raw run records."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .metrics import long_prefill, overlaps_decode, per_request, summarize
from .workload import read_json, write_json

AGGREGATES = (
    "short_ttft_p95_ms", "short_itl_p95_ms", "short_enqueue_lag_p95_ms",
    "short_max_itl_median_ms", "short_max_itl_max_ms",
    "output_tokens_per_s", "peak_kv_occupancy", "gpu_peak_allocated_bytes",
    "gpu_peak_reserved_bytes", "short_overlapping_long_prefill",
)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        table = csv.DictWriter(file, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def aggregate(summaries):
    rows = []
    for scenario in ("S", "M"):
        group = [row for row in summaries if row["scenario"] == scenario]
        valid = [
            row for row in group if row["status"] == "ok"
            and row["requests"] == row["completed"]
        ]
        for metric in AGGREGATES:
            values = [row[metric] for row in valid if row[metric] is not None]
            rows.append({
                "scenario": scenario, "metric": metric, "runs_total": len(group),
                "runs_valid": len(valid), "samples": len(values),
                "median": median(values) if values else None,
                "min": min(values, default=None), "max": max(values, default=None),
            })
    return rows


def plot(rows, mixed, out, synthetic, mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = " [SYNTHETIC]" if synthetic else (" [pilot]" if mode == "pilot" else "")
    groups = {}
    for row in rows:
        key = (row["run_id"].rsplit("-", 1)[0], row["request_id"])
        if row["role"] == "short" and row["max_itl_ms"] is not None:
            groups.setdefault(key, {})[row["scenario"]] = row["max_itl_ms"]
    pairs = [pair for pair in groups.values() if pair.keys() == {"S", "M"}]

    if pairs:
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        for pair in pairs:
            ax.plot([0, 1], [pair["S"], pair["M"]], "o-", alpha=0.38, color="#256c99")
        ax.set(xticks=[0, 1], xticklabels=["S  Short only", "M  Mixed"],
               xlim=(-0.25, 1.25), ylabel="Maximum inter-token gap (ms)",
               title=f"Paired short requests  (n={len(pairs)}){tag}")
        ax.grid(axis="y", alpha=0.20)
        fig.savefig(out / "maximum-pauses.png", dpi=160)
        plt.close(fig)

    if mixed is not None:
        fig, ax = plt.subplots(figsize=(10, 5.7), layout="constrained")
        for index, (start, end) in enumerate(long_prefill(mixed)):
            ax.axvspan(start, end, color="#e69437", alpha=0.36,
                       label="Long prefill step" if index == 0 else None)
        for index, row in enumerate(mixed["requests"]):
            times = row["token_times_ms"]
            ax.scatter(times, [index] * len(times), s=11,
                       color="#b35317" if row["role"] == "long" else "#256c99")
        ax.set(xlabel="Time since replay start (ms)", ylabel="Request ID",
               title=f"Token visibility  ({mixed['run_id']}){tag}",
               yticks=range(len(mixed["requests"])),
               yticklabels=[row["request_id"] for row in mixed["requests"]])
        ax.invert_yaxis()
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right")
        fig.savefig(out / "mixed-timeline.png", dpi=160)
        plt.close(fig)


def analyze(source, out, allow_synthetic=False):
    manifest = read_json(source / "manifest.json")
    if manifest["schema"] != 1 or manifest["mode"] not in {"formal", "pilot"}:
        raise ValueError("Analyze expects a stage 01 formal or pilot manifest")
    synthetic = manifest["data_kind"] == "synthetic"
    if manifest["data_kind"] != "gpu" and not (synthetic and allow_synthetic):
        raise ValueError("Synthetic fixtures require --allow-synthetic")

    runs = [read_json(source / f"run-{run_id}.json") for run_id in manifest["run_ids"]]
    if not runs or any(run["run_id"] != run_id for run_id, run in zip(manifest["run_ids"], runs)):
        raise ValueError("Run records disagree with the manifest")
    summaries = [summarize(run) for run in runs]
    requests = []
    valid = [run for run, summary in zip(runs, summaries)
             if summary["status"] == "ok" and summary["requests"] == summary["completed"]]
    for run in runs:
        intervals = long_prefill(run)
        for row in run["requests"]:
            item = per_request(row)
            requests.append({
                **{key: value for key, value in row.items()
                   if key not in {"token_times_ms", "output_token_ids"}},
                **item, "itl_ms": json.dumps(item["itl_ms"]),
                "overlaps_long_prefill": overlaps_decode(row, intervals),
            })
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per-run.csv", summaries)
    if requests:
        write_csv(out / "per-request.csv", requests)
    write_csv(out / "summary.csv", aggregate(summaries))
    mixed = next((run for run in valid if run["scenario"] == "M"), None)
    valid_ids = {run["run_id"] for run in valid}
    plot([row for row in requests if row["run_id"] in valid_ids], mixed, out, synthetic, manifest["mode"])
    write_json(out / "analysis.json", {
        "data_kind": manifest["data_kind"], "mode": manifest["mode"],
        "timeline_run_id": mixed["run_id"] if mixed else None,
        "run_ids": manifest["run_ids"], "valid_runs": sorted(valid_ids),
        "valid_runs_same_environment": (
            all(run.get("environment") == valid[0].get("environment") for run in valid)
            if valid else None
        ),
        "mixed_runs_without_overlap": [
            row["run_id"] for row in summaries
            if row["scenario"] == "M" and not row["short_overlapping_long_prefill"]
        ],
    })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Defaults to <input>/analysis")
    parser.add_argument("--allow-synthetic", action="store_true", help="For local test fixtures only")
    args = parser.parse_args()
    if args.out is None:
        args.out = args.input / "analysis"
    summaries = analyze(args.input, args.out, args.allow_synthetic)
    print(f"Analyzed {len(summaries)} runs; wrote tables and available figures to {args.out}")


if __name__ == "__main__":
    main()
