"""Derive latency, throughput, cache and overlap metrics from raw replay records."""
from collections import Counter
from statistics import median


def per_request(row):
    times = row["token_times_ms"]
    itl = [end - start for start, end in zip(times, times[1:])]
    enqueue = row["enqueue_ms"]
    return {
        "ttft_ms": times[0] - row["arrival_ms"] if times else None,
        "enqueue_lag_ms": enqueue - row["arrival_ms"] if enqueue is not None else None,
        "itl_ms": itl,
        "max_itl_ms": max(itl, default=None),
    }


def p95(values):
    # Linear interpolation at the 0.95 quantile, including the singleton case.
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * 0.95
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def long_prefill(run):
    ids = {row["request_id"] for row in run["requests"] if row["role"] == "long"}
    return [
        (step["start_ms"], step["end_ms"])
        for step in run["steps"]
        if step["phase"] == "prefill" and ids.intersection(step["participants"])
    ]


def overlaps_decode(row, intervals):
    times = row["token_times_ms"]
    return any(
        max(first, start) < min(last, end)
        for first, last in zip(times, times[1:])
        for start, end in intervals
    )


def summarize(run):
    rows = run["requests"]
    counts = Counter(row["status"] for row in rows)
    completed = [row for row in rows if row["status"] == "ok"]
    short = [row for row in completed if row["role"] == "short"]
    metrics = [per_request(row) for row in short]
    ttft = [item["ttft_ms"] for item in metrics if item["ttft_ms"] is not None]
    lag = [item["enqueue_lag_ms"] for item in metrics if item["enqueue_lag_ms"] is not None]
    itl = [interval for item in metrics for interval in item["itl_ms"]]
    pauses = [item["max_itl_ms"] for item in metrics if item["max_itl_ms"] is not None]
    total_output = sum(row["output_tokens"] for row in completed)
    elapsed_ms = (
        max(row["finish_ms"] for row in completed) - min(row["arrival_ms"] for row in rows)
        if completed else None
    )
    occupancy = [
        1 - free / step["total_blocks"]
        for step in run["steps"] if step["total_blocks"]
        for free in (step["free_before_postprocess"], step["free_after_postprocess"])
        if free is not None
    ]
    intervals = long_prefill(run)
    return {
        "run_id": run["run_id"], "scenario": run["scenario"], "status": run["status"],
        "error": run.get("error"), "requests": len(rows), "completed": len(completed),
        "failed": counts["failed"], "timeout": counts["timeout"], "unfinished": counts["unfinished"],
        "short_completed": len(short), "short_ttft_samples": len(ttft),
        "short_itl_samples": len(itl), "short_pause_samples": len(pauses),
        "short_ttft_p95_ms": p95(ttft), "short_itl_p95_ms": p95(itl),
        "short_enqueue_lag_p95_ms": p95(lag),
        "short_max_itl_median_ms": median(pauses) if pauses else None,
        "short_max_itl_max_ms": max(pauses, default=None),
        "output_tokens": total_output, "elapsed_ms": elapsed_ms,
        "output_tokens_per_s": total_output / (elapsed_ms / 1000) if elapsed_ms and elapsed_ms > 0 else None,
        "peak_kv_occupancy": max(occupancy, default=None),
        "total_kv_blocks": (run.get("initial_cache") or {}).get("total_blocks"),
        "gpu_peak_allocated_bytes": run.get("gpu_peak_allocated_bytes"),
        "gpu_peak_reserved_bytes": run.get("gpu_peak_reserved_bytes"),
        "long_prefill_steps": len(intervals),
        "short_overlapping_long_prefill": sum(overlaps_decode(row, intervals) for row in short),
        "latest_short_first_token_ms": max((row["token_times_ms"][0] for row in short), default=None),
        "earliest_short_finish_ms": min((row["finish_ms"] for row in short), default=None),
    }
