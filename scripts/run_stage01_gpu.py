#!/usr/bin/env python3
"""Prepare, run, and bundle the FlowInfer stage 01 single-GPU experiment."""

import argparse
import copy
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import venv

ROOT = Path(__file__).resolve().parents[1]
FLASH_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    "#sha256=f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb"
)
MODEL_FILES = {
    "config.json": "model_config_sha256",
    "tokenizer_config.json": "tokenizer_config_sha256",
    "tokenizer.json": "tokenizer_sha256",
    "model.safetensors": "weights_sha256",
}
CUDA_CHECK = """
import json
from importlib.metadata import version

import torch
from flash_attn import flash_attn_func

assert torch.__version__ == "2.8.0+cu128", torch.__version__
assert torch.compiled_with_cxx11_abi()
assert version("flash-attn").split("+", 1)[0] == "2.8.3"
assert torch.cuda.device_count() == 1, "Expose one GPU with CUDA_VISIBLE_DEVICES"
assert torch.cuda.is_bf16_supported(), "Native BF16 is required"
free, total = torch.cuda.mem_get_info()
assert total >= 20 * 1024**3, "Use a 24 GB or larger GPU"
assert free >= 0.90 * total, "Select an idle GPU"
q = torch.ones((1, 32, 4, 64), device="cuda", dtype=torch.bfloat16)
output = flash_attn_func(q, q, q, causal=True)
assert torch.isfinite(output).all().item(), "FlashAttention CUDA test failed"
print(json.dumps({
    "gpu": torch.cuda.get_device_name(),
    "gpu_memory_bytes": total,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "flash_attn": version("flash-attn"),
}), flush=True)
"""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(command, **kwargs):
    return subprocess.run(command, cwd=ROOT, check=True, **kwargs)


def preflight(args):
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise RuntimeError("Run this launcher on the Linux x86-64 GPU instance")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12 for the pinned CUDA wheels")
    for program in ("git", "nvidia-smi"):
        if not shutil.which(program):
            raise RuntimeError(f"Missing executable: {program}")
    run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    with socket.socket() as port:
        try:
            port.bind(("127.0.0.1", 2333))
        except OSError as exc:
            raise RuntimeError("nano-vLLM needs local port 2333 free") from exc
    if not args.reuse_env and shutil.disk_usage(ROOT).free < 16 * 1024**3:
        raise RuntimeError("Allow at least 16 GiB free in the extracted package filesystem")


def prepare_python(reuse_env):
    if reuse_env:
        python = sys.executable
    else:
        env = ROOT / ".venv-gpu"
        python = str(env / "bin/python")
        if not Path(python).exists():
            venv.EnvBuilder(with_pip=True).create(env)
        pip = [python, "-m", "pip", "install", "--disable-pip-version-check"]
        run([*pip, "--upgrade", "pip"])
        run([*pip, "--index-url", "https://download.pytorch.org/whl/cu128", "torch==2.8.0"])
        run([*pip, FLASH_WHEEL])
        run([*pip, "-r", "requirements-gpu.txt"])
    run([python, "-m", "pip", "check"])
    run([python, "-c", CUDA_CHECK])
    run([python, "-m", "pytest", "-q"])
    return python


def check_model(model, config):
    for filename, key in MODEL_FILES.items():
        with (model / filename).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != config[key]:
                raise ValueError(f"{filename} does not match the pinned revision")


def prepare_model(python, args, config):
    if args.model:
        model = args.model.resolve()
    else:
        model = (ROOT / ".model-cache" / config["model_revision"]).resolve()
        model.mkdir(parents=True, exist_ok=True)
        command = [
            python, "-c",
            "import sys; from huggingface_hub import snapshot_download; "
            "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], "
            "local_dir=sys.argv[3], allow_patterns=sys.argv[4:], token=False, max_workers=2)",
            config["model_id"], config["model_revision"], str(model), *MODEL_FILES,
        ]
        try:
            check_model(model, config)
            return model
        except (FileNotFoundError, ValueError):
            pass
        configured_endpoint = os.environ.get("HF_ENDPOINT")
        endpoints = [configured_endpoint] if configured_endpoint else [
            "https://huggingface.co", "https://hf-mirror.com",
        ]
        for endpoint in endpoints:
            print(f"Downloading fixed model files from {endpoint}", flush=True)
            try:
                run(command, env={
                    **os.environ,
                    "HF_ENDPOINT": endpoint,
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_HUB_DISABLE_XET": "1",
                    "HF_HUB_ETAG_TIMEOUT": "8",
                    "HF_HUB_DOWNLOAD_TIMEOUT": "30",
                }, timeout=600)
                check_model(model, config)
                return model
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, ValueError):
                if endpoint == endpoints[-1]:
                    raise
    check_model(model, config)
    return model


def workload(python, config, model, output):
    run([
        python, "-m", "benchmarks.workload", "--config", str(config),
        "--tokenizer", str(model / "tokenizer.json"), "--out", str(output),
    ])


def replay(python, config, model, output, *options):
    run([
        python, "-m", "benchmarks.replay", "--config", str(config),
        "--model", str(model), "--out", str(output), *options,
    ])


def analyze(python, directory):
    run([python, "-m", "benchmarks.analyze", "--input", str(directory)])
    with (directory / "analysis/per-run.csv").open(encoding="utf-8", newline="") as file:
        return {row["scenario"]: row for row in csv.DictReader(file)}


def calibrate(python, model, base, output):
    # Within each output length, try the fixed initial offset and then the
    # midpoint of the observed control group's common generation window.
    for short_limit in (base["scenarios"]["S"]["short"]["max_output_tokens"], 128):
        config = copy.deepcopy(base)
        config["scenarios"]["S"]["short"]["max_output_tokens"] = short_limit
        long = config["scenarios"]["M"]["long"]
        for attempt in (1, 2):
            label = f"pilot-{short_limit}-{attempt}"
            config_path = output / f"{label}.json"
            traces = output / f"{label}-workloads"
            directory = output / label
            write_json(config_path, config)
            workload(python, config_path, model, traces)
            replay(python, config_path, model, directory, "--pilot", "--workloads", str(traces))
            summaries = analyze(python, directory)
            mixed = summaries["M"]
            short_count = config["scenarios"]["S"]["short"]["count"]
            overlap = int(mixed["short_overlapping_long_prefill"])
            print(f"{label}: {overlap}/{short_count} short requests overlap", flush=True)
            if int(mixed["long_prefill_steps"]) and overlap >= (short_count + 1) // 2:
                return config, label
            control = summaries["S"]
            start = float(control["latest_short_first_token_ms"])
            end = float(control["earliest_short_finish_ms"])
            if end <= start:
                break
            offset = round((start + end) / 2, 3)
            if offset == long["arrival_ms"]:
                break
            long["arrival_ms"] = offset
    raise RuntimeError("Pilot never reached the required prefill overlap")


def verify_formal(directory):
    manifest = read_json(directory / "manifest.json")
    report = read_json(directory / "analysis/analysis.json")
    expected = manifest["config"]["repeats"] * 2
    if manifest["data_kind"] != "gpu" or manifest["mode"] != "formal":
        raise RuntimeError("Formal result provenance is missing")
    if len(report["valid_runs"]) != expected or not report["valid_runs_same_environment"]:
        raise RuntimeError("Some formal rounds failed or used inconsistent environments")
    if report["mixed_runs_without_overlap"]:
        raise RuntimeError("At least one formal mixed round lacked prefill overlap")
    for filename in ("maximum-pauses.png", "mixed-timeline.png"):
        if not (directory / "analysis" / filename).is_file():
            raise RuntimeError(f"Missing analysis figure: {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Existing Qwen3-0.6B directory at the pinned revision")
    parser.add_argument("--reuse-env", action="store_true", help="Use the current Python 3.12 environment")
    args = parser.parse_args()
    root = ROOT / "runs"
    root.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / f"flowinfer-stage01-{stamp}"
    output.mkdir()
    archive = output.with_name(f"{output.name}-return.tar.gz")
    status = {"status": "failed", "stage": "preflight"}
    try:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        os.environ.setdefault("MPLCONFIGDIR", str(root / "matplotlib-cache"))
        preflight(args)
        status["stage"] = "install and CUDA check"
        python = prepare_python(args.reuse_env)
        config_path = ROOT / "configs/stage01.json"
        base = read_json(config_path)

        status["stage"] = "model verification"
        model = prepare_model(python, args, base)
        status["stage"] = "smoke"
        replay(python, config_path, model, output / "smoke", "--smoke")

        status["stage"] = "pilot"
        frozen, pilot = calibrate(python, model, base, output)
        path = output / "frozen-stage01.json"
        write_json(path, frozen)
        status["selected_pilot"] = pilot

        status["stage"] = "formal"
        traces = output / "formal-workloads"
        directory = output / "formal"
        workload(python, path, model, traces)
        try:
            replay(python, path, model, directory, "--workloads", str(traces))
        except subprocess.CalledProcessError:
            manifest_path = directory / "manifest.json"
            if manifest_path.exists() and all(
                (directory / f"run-{run_id}.json").exists()
                for run_id in read_json(manifest_path)["run_ids"]
            ):
                analyze(python, directory)
            raise
        analyze(python, directory)
        verify_formal(directory)
        status.update(status="ok", stage="complete")
    finally:
        write_json(output / "return-status.json", status)
        with tarfile.open(archive, "w:gz") as file:
            file.add(output, arcname=output.name)
        print(f"Return archive ({status['status']}): {archive}", flush=True)


if __name__ == "__main__":
    main()
