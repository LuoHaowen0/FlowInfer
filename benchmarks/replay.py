"""Run open-loop timed replay against the pinned nano-vLLM baseline."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

from .workload import (
    Request, make_workloads, read_json, sha256_file, tokenizer_at, trace_records, write_json,
)


def request_rows(requests, scenario, run_id):
    return [
        {
            "scenario": scenario, "run_id": run_id,
            "request_id": request.request_id, "role": request.role,
            "arrival_ms": request.arrival_ms, "input_tokens": len(request.token_ids),
            "max_output_tokens": request.max_output_tokens,
            "ignore_eos": request.ignore_eos,
            "enqueue_ms": None, "seq_id": None, "token_times_ms": [],
            "output_token_ids": [], "output_tokens": 0, "finish_ms": None,
            "status": "unfinished",
        }
        for request in requests
    ]


def run_replay(engine, requests, scenario, run_id, timeout_s, clock=time.monotonic, sleep=time.sleep):
    requests = sorted(requests, key=lambda request: request.arrival_ms)
    rows = request_rows(requests, scenario, run_id)
    if len({req.request_id for req in requests}) != len(requests):
        raise ValueError("Duplicate request IDs")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive and finite")
    by_seq = {}
    steps = []
    next_request = 0
    error = None
    timed_out = False
    initial_cache = engine.cache()
    start = clock()
    deadline = start + timeout_s

    def relative(absolute):
        return (absolute - start) * 1000

    while next_request < len(requests) or not engine.is_idle():
        if clock() >= deadline:
            timed_out = True
            break
        try:
            # Check the clock for each enqueue in case further requests become due.
            while next_request < len(requests):
                request = requests[next_request]
                arrival = start + request.arrival_ms / 1000
                now = clock()
                if now >= deadline or now < arrival:
                    break
                row = rows[next_request]
                next_request += 1
                row["enqueue_ms"] = relative(now)
                try:
                    seq_id = engine.enqueue(request)
                    if seq_id in by_seq:
                        raise RuntimeError(f"Duplicate upstream sequence ID {seq_id}")
                except Exception:
                    row["status"] = "failed"
                    raise
                row["seq_id"] = seq_id
                by_seq[seq_id] = row

            if clock() >= deadline:
                timed_out = True
                break
            if engine.is_idle():
                if next_request < len(requests):
                    arrival = start + requests[next_request].arrival_ms / 1000
                    sleep(max(0, min(arrival, deadline) - clock()))
                continue

            step = engine.step(clock)
            for seq_id, token_id in step.emitted.items():
                row = by_seq[seq_id]
                if row["status"] != "unfinished":
                    raise RuntimeError(f"Unexpected output after finish for sequence {seq_id}")
                row["token_times_ms"].append(relative(step.visible))
                row["output_token_ids"].append(token_id)
                row["output_tokens"] += 1
            steps.append({
                "start_ms": relative(step.start), "end_ms": relative(step.visible),
                "phase": step.phase,
                "participants": {
                    by_seq[seq_id]["request_id"]: num for seq_id, num in step.participants.items()
                },
                "processed_tokens": sum(step.participants.values()),
                "free_before_postprocess": step.free_before_postprocess,
                "free_after_postprocess": step.free_after_postprocess,
                "total_blocks": step.total_blocks,
            })
            for seq_id, output_ids in step.finished:
                row = by_seq[seq_id]
                if row["status"] != "unfinished":
                    raise RuntimeError(f"Duplicate finish for sequence {seq_id}")
                row["finish_ms"] = relative(step.visible)
                if row["output_token_ids"] != output_ids:
                    row["status"] = "failed"
                    raise RuntimeError(f"Observed tokens disagree with step for sequence {seq_id}")
                limit = row["max_output_tokens"]
                if not 0 < len(output_ids) <= limit or (
                    row["ignore_eos"] and len(output_ids) != limit
                ):
                    row["status"] = "failed"
                    raise RuntimeError(f"Unexpected final output length for sequence {seq_id}")
                row["status"] = "ok"

            if clock() >= deadline:
                timed_out = True
                break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break

    for row in rows:
        if row["status"] == "unfinished" and row["enqueue_ms"] is not None:
            row["status"] = "timeout" if timed_out else "failed"
            if error is None and not timed_out:
                error = "Engine became idle with an unfinished sequence"
    final_cache = engine.cache()
    if timed_out:
        error = f"Replay exceeded {timeout_s} s"
    elif error is None and initial_cache is not None and final_cache != initial_cache:
        error = "KV free block count did not return to its initial value"
    return {
        "scenario": scenario, "run_id": run_id,
        "status": "timeout" if timed_out else ("failed" if error else "ok"),
        "error": error, "requests": rows, "steps": steps,
        "initial_cache": initial_cache, "final_cache": final_cache,
    }


def git_revision():
    root = Path(__file__).resolve().parent.parent
    try:
        repo = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if Path(repo).resolve() != root:
            return {"commit": None, "dirty": None}
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        return {"commit": revision, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def source_digest():
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for path in sorted((root / "benchmarks").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def gpu_environment(torch, engine):
    props = torch.cuda.get_device_properties(0)
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    config = engine.model_runner.config
    return {
        "python": platform.python_version(),
        "os": platform.system(), "architecture": platform.machine(),
        "gpu": props.name, "gpu_memory_bytes": props.total_memory,
        "nvidia_drivers": sorted(set(smi)), "cuda": torch.version.cuda,
        "precision": str(config.hf_config.dtype),
        "effective_max_model_len": config.max_model_len,
        "kv_block_size": config.kvcache_block_size,
        "total_kv_blocks": config.num_kvcache_blocks,
        "packages": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("torch", "triton", "flash-attn", "transformers", "nano-vllm",
                        "tokenizers", "xxhash", "numpy")
        },
    }


def run_unobserved(adapter, requests):
    """Use upstream step directly for the fixed, simultaneous smoke batch."""
    ids = {adapter.enqueue(req): req.request_id for req in requests}
    if len(ids) != len(requests):
        raise RuntimeError("Duplicate sequence IDs in smoke batch")
    outputs = {}
    while not adapter.is_idle():
        finished, _ = adapter.engine.step()
        for seq_id, tokens in finished:
            request_id = ids[seq_id]
            if request_id in outputs:
                raise RuntimeError(f"Duplicate finish for {request_id}")
            outputs[request_id] = tokens
    if set(outputs) != set(ids.values()):
        raise RuntimeError("Unexpected smoke completion set")
    return outputs


def warm_up(adapter):
    # Uppercase text is independent of the lowercase benchmark prefixes.
    token_ids = adapter.engine.tokenizer.encode("WARMUP Sequence. " * 60)
    req = Request("warmup", "warmup", 0, tuple(token_ids[:256]), 16)
    before = adapter.cache()
    outputs = run_unobserved(adapter, [req])
    if len(outputs[req.request_id]) != req.max_output_tokens or adapter.cache() != before:
        raise RuntimeError("Warm-up did not finish with all its KV blocks free")


def worker(job):
    from .nano_adapter import open_engine

    config = job["config"]
    requests = [Request(**{**row, "token_ids": tuple(row["token_ids"])}) for row in job["requests"]]
    scenario, run_id = job["scenario"], job["run_id"]
    with open_engine(config, job["model"]) as (adapter, torch):
        engine = adapter.engine
        env = gpu_environment(torch, engine)
        warm_up(adapter)
        if job["mode"] == "smoke-natural":
            request = Request(
                "natural", "demo", 0,
                tuple(engine.tokenizer.apply_chat_template(
                    [{"role": "user", "content": "Name two uses of a key-value cache."}],
                    tokenize=True, return_dict=False, add_generation_prompt=True,
                    enable_thinking=False,
                )), 64, ignore_eos=False,
            )
            requests = [request]

        if any(len(req.token_ids) + req.max_output_tokens > env["effective_max_model_len"] for req in requests):
            raise ValueError("Request exceeds the effective model context length")
        torch.manual_seed(config["seed"])
        torch.cuda.reset_peak_memory_stats()
        if job["mode"] == "smoke-unobserved":
            initial = adapter.cache()
            outputs = run_unobserved(adapter, requests)
            result = {
                "status": "ok" if adapter.cache() == initial else "failed",
                "output_token_ids": outputs,
                "initial_cache": initial, "final_cache": adapter.cache(),
            }
        else:
            result = run_replay(adapter, requests, scenario, run_id, config["timeout_s"])
            if job["mode"] == "smoke-natural":
                ids = result["requests"][0]["output_token_ids"]
                result["output_excerpt"] = engine.tokenizer.decode(ids, skip_special_tokens=True)[:400]
        result["environment"] = env
        result["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        # Keep a completed record even if the process hangs during teardown.
        write_json(Path(job["output"]), result)


def replay_jobs(config, workloads, mode):
    if mode == "smoke":
        from dataclasses import replace

        pair = [
            replace(workloads["S"][0], max_output_tokens=8),
            replace(workloads["M"][-1], arrival_ms=0, max_output_tokens=8),
        ]
        return [
            ("smoke-natural", "demo", []),
            ("smoke-observed", "pair", pair),
            ("smoke-unobserved", "pair", pair),
        ]
    repeat = 1 if mode == "pilot" else config["repeats"]
    return [
        (f"{index:02d}-{scenario}", scenario, workloads[scenario])
        for index in range(1, repeat + 1)
        for scenario in ("SM" if index % 2 else "MS")
    ]


def execute_job(job, requests, output):
    config = job["config"]
    timeout = config["timeout_s"] + 300  # Allow weight loading and GPU initialization.
    status = "failed"
    error = None
    partial = output.with_suffix(".partial")
    try:
        child = subprocess.run(
            [sys.executable, "-m", "benchmarks.replay", "--worker"],
            input=json.dumps({**job, "output": str(partial.resolve())}), text=True, timeout=timeout,
        )
        if child.returncode != 0:
            error = f"Worker exited with code {child.returncode}; see terminal"
    except subprocess.TimeoutExpired:
        status, error = "timeout", f"Worker exceeded its {timeout:g} s hard timeout"

    if partial.exists():
        result = read_json(partial)
        partial.unlink()
    else:
        result = {
            "scenario": job["scenario"], "run_id": job["run_id"],
            "requests": request_rows(requests, job["scenario"], job["run_id"]),
            "steps": [], "initial_cache": None, "final_cache": None,
        }
        error = error or "Worker returned no result"
    if error:
        result["status"] = status
        result["error"] = error
    write_json(output, result)
    return result


def main():
    if sys.argv[1:] == ["--worker"]:
        worker(json.load(sys.stdin))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stage01.json"))
    parser.add_argument("--model", type=Path, required=True, help="Pinned local model directory")
    parser.add_argument("--workloads", type=Path, default=Path("workloads/stage01"))
    parser.add_argument("--out", type=Path, required=True, help="New directory for a single experiment")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    if config["engine"]["tensor_parallel_size"] != 1:
        parser.error("This benchmark requires a single GPU")
    if type(config["repeats"]) is not int or config["repeats"] < 3:
        parser.error("Formal runs require at least three repeats")
    if not math.isfinite(config["timeout_s"]) or config["timeout_s"] <= 0:
        parser.error("timeout_s must be positive and finite")
    if args.out.exists():
        parser.error("Choose a new output directory to retain previous runs")

    tokenizer = tokenizer_at(config, args.model / "tokenizer.json")
    weights = list(args.model.glob("*.safetensors"))
    if weights != [args.model / "model.safetensors"] or sha256_file(weights[0]) != config["weights_sha256"]:
        parser.error("The model directory must contain the pinned Qwen3-0.6B weights")
    for filename, key in (("config.json", "model_config_sha256"),
                          ("tokenizer_config.json", "tokenizer_config_sha256")):
        if sha256_file(args.model / filename) != config[key]:
            parser.error(f"{filename} does not match the pinned model revision")
    workloads = make_workloads(config, lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
    traces = trace_records(workloads)
    if not args.smoke:
        for scenario, trace in traces.items():
            if trace != read_json(args.workloads / f"{scenario}.json"):
                parser.error(f"{scenario} trace disagrees with config and tokenizer. Regenerate workloads.")

    mode = "smoke" if args.smoke else ("pilot" if args.pilot else "formal")
    jobs = replay_jobs(config, workloads, mode)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": 1, "data_kind": "gpu", "mode": mode, "config": config,
        "flowinfer_git": git_revision(), "benchmark_source_sha256": source_digest(),
        "run_ids": [run_id for run_id, _, _ in jobs],
    }
    write_json(args.out / "manifest.json", manifest)
    for scenario, trace in traces.items():
        write_json(args.out / f"workload-{scenario}.json", trace)

    results = {}
    for run_id, scenario, requests in jobs:
        records = [
            {field: getattr(req, field) for field in Request.__dataclass_fields__}
            for req in requests
        ]
        job = {
            "config": config, "model": str(args.model.resolve()), "requests": records,
            "scenario": scenario, "run_id": run_id, "mode": run_id if args.smoke else mode,
        }
        result = execute_job(job, requests, args.out / f"run-{run_id}.json")
        print(f"{run_id}: {result['status']}", flush=True)
        results[run_id] = result

    all_ok = all(result["status"] == "ok" for result in results.values())
    if args.smoke and all_ok:
        observed = {
            row["request_id"]: row["output_token_ids"]
            for row in results["smoke-observed"]["requests"]
        }
        matches = observed == results["smoke-unobserved"]["output_token_ids"]
        excerpt = results["smoke-natural"]["output_excerpt"]
        write_json(args.out / "smoke-checks.json", {
            "observed_vs_upstream_ids_match": matches,
            "natural_output_excerpt": excerpt,
        })
        print(f"Natural output: {excerpt}")
        print(f"Fixed-batch token IDs agree: {matches}")
        all_ok = matches and bool(excerpt.strip())
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
