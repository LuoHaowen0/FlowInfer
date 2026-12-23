from collections import deque
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from benchmarks import replay
from benchmarks.analyze import analyze
from benchmarks.metrics import per_request, summarize
from benchmarks.nano_adapter import NanoAdapter, Step
from benchmarks.replay import replay_jobs, run_replay
from benchmarks.workload import Request, make_workloads, read_json, trace_records, write_json


class FakeClock:
    """All timing produced by this fixture is synthetic."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def request(name="a", arrival_ms=0, limit=1, role="short"):
    return Request(name, role, arrival_ms, (5, 6), limit)


class FakeEngine:
    def __init__(self, clock):
        self.clock = clock
        self.active = {}
        self.sequence_id = 40
        self.batches = []

    def enqueue(self, req):
        self.sequence_id += 1
        self.active[self.sequence_id] = (req, [])
        return self.sequence_id

    def cache(self):
        return None

    def is_idle(self):
        return not self.active

    def step(self, clock):
        self.batches.append(list(self.active))
        start = clock()
        self.clock.advance(0.002)
        participants, emitted, finished = {}, {}, []
        for seq_id, (req, outputs) in list(self.active.items()):
            participants[seq_id] = 1
            token_id = seq_id * 10 + len(outputs)
            outputs.append(token_id)
            emitted[seq_id] = token_id
            if len(outputs) == req.max_output_tokens:
                finished.append((seq_id, outputs))
                del self.active[seq_id]
        return Step(start, clock(), "decode", participants, emitted, finished)


@pytest.fixture
def synthetic_engine():
    clock = FakeClock()
    return FakeEngine(clock), clock


def run(synthetic_engine, requests, scenario="S", run_id="01-S", timeout_s=1):
    engine, clock = synthetic_engine
    return run_replay(engine, requests, scenario, run_id, timeout_s, clock, clock.advance)


@pytest.fixture
def config():
    return read_json(Path("configs/stage01.json"))


def word_encode(text):
    return [int.from_bytes(word.encode(), "big") for word in text.split()]


def test_seed_regenerates_identical_paired_traces(config):
    first = trace_records(make_workloads(config, word_encode))
    assert first == trace_records(make_workloads(config, word_encode))
    other_seed = {**config, "seed": config["seed"] + 1}
    assert first != trace_records(make_workloads(other_seed, word_encode))
    assert first["S"] == [{**row, "scenario": "S"} for row in first["M"][:-1]]
    assert len({row["token_ids"][0] for row in first["M"]}) == 17
    assert [row["input_tokens"] for row in first["M"]] == [128] * 16 + [2048]


def test_alternating_repeat_order(config):
    jobs = replay_jobs(config, make_workloads(config, word_encode), "formal")
    assert [name for name, _, _ in jobs] == ["01-S", "01-M", "02-M", "02-S", "03-S", "03-M"]


def test_worker_entry_reads_job_from_stdin(monkeypatch):
    jobs = []
    monkeypatch.setattr(sys, "argv", ["replay.py", "--worker"])
    monkeypatch.setattr(sys, "stdin", StringIO('{"run_id": "01-S"}'))
    monkeypatch.setattr(replay, "worker", jobs.append)
    replay.main()
    assert jobs == [{"run_id": "01-S"}]


def test_same_arrival_batches_all_requests(synthetic_engine):
    result = run(synthetic_engine, [request("a"), request("b")])
    engine, _ = synthetic_engine
    assert engine.batches == [[41, 42]]
    rows = result["requests"]
    assert rows[0]["token_times_ms"] == rows[1]["token_times_ms"]
    assert [row["status"] for row in rows] == ["ok", "ok"]


def test_idle_then_future_arrival(synthetic_engine):
    result = run(synthetic_engine, [request(), request("b", arrival_ms=30)])
    assert result["status"] == "ok"
    rows = result["requests"]
    assert rows[0]["finish_ms"] < rows[1]["enqueue_ms"]
    assert rows[1]["enqueue_ms"] == pytest.approx(30)


def test_overdue_request_joins_running_request(synthetic_engine):
    engine, _ = synthetic_engine
    result = run(synthetic_engine, [request(limit=4), request("b", arrival_ms=1)])
    assert result["status"] == "ok"
    assert engine.batches[:2] == [[41], [41, 42]]
    assert result["requests"][1]["enqueue_ms"] == pytest.approx(2)


def test_one_token_has_no_itl(synthetic_engine):
    result = run(synthetic_engine, [request()])
    row = result["requests"][0]
    assert row["output_tokens"] == 1
    assert row["finish_ms"] == row["token_times_ms"][0]
    assert per_request(row)["itl_ms"] == []
    assert per_request(row)["max_itl_ms"] is None


def test_timeout_keeps_partial_outputs_and_unsent_requests(synthetic_engine):
    result = run(synthetic_engine, [request(limit=8), request("b", arrival_ms=20)], timeout_s=0.005)
    assert result["status"] == "timeout"
    assert [row["status"] for row in result["requests"]] == ["timeout", "unfinished"]
    assert result["requests"][0]["output_tokens"] == 3


def test_entirely_future_arrival_times_out(synthetic_engine):
    result = run(synthetic_engine, [request(arrival_ms=20)], timeout_s=0.005)
    assert result["status"] == "timeout"
    assert result["steps"] == []
    assert result["requests"][0]["enqueue_ms"] is None


def test_enqueue_failure_and_unfinished(synthetic_engine, monkeypatch):
    def fail(_):
        raise ValueError("synthetic enqueue error")

    engine, _ = synthetic_engine
    monkeypatch.setattr(engine, "enqueue", fail)
    result = run(synthetic_engine, [request("a"), request("b")])
    assert result["status"] == "failed"
    assert "synthetic enqueue error" in result["error"]
    assert [row["status"] for row in result["requests"]] == ["failed", "unfinished"]


def test_step_failure_and_unsent(synthetic_engine, monkeypatch):
    def fail(_):
        raise ValueError("synthetic step error")

    engine, _ = synthetic_engine
    monkeypatch.setattr(engine, "step", fail)
    result = run(synthetic_engine, [request("a"), request("b", arrival_ms=20)])
    assert result["status"] == "failed"
    assert [row["status"] for row in result["requests"]] == ["failed", "unfinished"]


def test_duplicate_finish_fails_without_counting_twice(synthetic_engine, monkeypatch):
    engine, _ = synthetic_engine
    original = engine.step

    def duplicate(clock):
        step = original(clock)
        step.finished.extend(list(step.finished))
        return step

    monkeypatch.setattr(engine, "step", duplicate)
    result = run(synthetic_engine, [request()])
    assert result["status"] == "failed"
    assert "Duplicate finish" in result["error"]
    assert summarize(result)["completed"] == 1
    assert summarize(result)["output_tokens"] == 1


def test_final_sequence_must_match_observation(synthetic_engine, monkeypatch):
    engine, _ = synthetic_engine
    original = engine.step

    def mismatch(clock):
        step = original(clock)
        step.finished = [(seq_id, tokens + [0]) for seq_id, tokens in step.finished]
        return step

    monkeypatch.setattr(engine, "step", mismatch)
    result = run(synthetic_engine, [request("a"), request("b")])
    assert result["status"] == "failed"
    assert result["requests"][0]["status"] == "failed"
    assert summarize(result)["output_tokens"] == 0


def test_output_totals_and_throughput(synthetic_engine):
    result = run(synthetic_engine, [request("a", arrival_ms=10, limit=2),
                                    request("b", arrival_ms=10, limit=3)])
    summary = summarize(result)
    assert summary["output_tokens"] == 5
    assert summary["elapsed_ms"] == pytest.approx(6)
    assert summary["output_tokens_per_s"] == pytest.approx(5 / 0.006)
    assert summary["short_itl_samples"] == 3
    assert summary["peak_kv_occupancy"] is None


def test_hand_calculated_latency():
    result = per_request({"arrival_ms": 10, "enqueue_ms": 13, "token_times_ms": [30, 35, 55]})
    assert result == {"ttft_ms": 20, "enqueue_lag_ms": 3, "itl_ms": [5, 20], "max_itl_ms": 20}


class ChunkedScheduler:
    """Small synthetic scheduler exercising the pinned postprocess contract."""

    def __init__(self):
        self.waiting = deque()
        self.block_manager = SimpleNamespace(free_block_ids=list(range(10)), blocks=list(range(10)))
        self.calls = 0

    def postprocess(self, seqs, token_ids, is_prefill):
        self.calls += 1
        seq = seqs[0]
        seq.num_scheduled_tokens = 0
        if self.calls == 2:
            seq.num_completion_tokens += 1
            seq.last_token = token_ids[0]
            self.waiting.popleft()
            self.block_manager.free_block_ids.extend([8, 9])


class ChunkedEngine:
    def __init__(self):
        self.scheduler = ChunkedScheduler()

    def add_request(self, token_ids, sampling_params):
        self.scheduler.waiting.append(SimpleNamespace(
            seq_id=991, num_completion_tokens=0, num_scheduled_tokens=0,
        ))

    def is_finished(self):
        return not self.scheduler.waiting

    def step(self):
        seq = self.scheduler.waiting[0]
        seq.num_scheduled_tokens = 2
        if self.scheduler.calls == 0:
            del self.scheduler.block_manager.free_block_ids[-2:]
        self.scheduler.postprocess([seq], [10], True)
        return ([(991, [10])] if self.is_finished() else []), 2


def test_chunked_prefill_does_not_emit_until_final_step():
    engine = ChunkedEngine()
    adapter = NanoAdapter(engine, SimpleNamespace, 0.7)
    clock = FakeClock()
    result = run_replay(adapter, [request()], "S", "01-S", 1, clock, clock.advance)
    assert result["status"] == "ok"
    assert engine.scheduler.calls == 2
    assert "postprocess" not in vars(engine.scheduler)
    assert len(result["steps"]) == 2
    row = result["requests"][0]
    assert row["seq_id"] == 991
    assert row["output_token_ids"] == [10]
    assert len(row["token_times_ms"]) == 1
    assert result["final_cache"] == {"free_blocks": 10, "total_blocks": 10}
    assert summarize(result)["peak_kv_occupancy"] == pytest.approx(0.2)


def test_analysis_rebuilds_tables_and_figures(tmp_path):
    short = request("short", limit=4)
    engine = FakeEngine(FakeClock())
    baseline = run((engine, engine.clock), [short])
    engine = FakeEngine(FakeClock())
    mixed = run((engine, engine.clock), [short, request("long", 3, role="long")], "M", "01-M")
    for step in mixed["steps"]:
        if "long" in step["participants"]:
            step["phase"] = "prefill"
    write_json(tmp_path / "manifest.json", {
        "schema": 1, "mode": "pilot", "data_kind": "synthetic", "run_ids": ["01-S", "01-M"],
    })
    for record in (baseline, mixed):
        write_json(tmp_path / f"run-{record['run_id']}.json", record)

    output = tmp_path / "analysis"
    with pytest.raises(ValueError, match="Synthetic"):
        analyze(tmp_path, output)
    summaries = analyze(tmp_path, output, allow_synthetic=True)
    assert summaries[1]["short_overlapping_long_prefill"] == 1
    assert read_json(output / "analysis.json")["data_kind"] == "synthetic"
    for name in ("per-request.csv", "per-run.csv", "summary.csv", "maximum-pauses.png", "mixed-timeline.png"):
        assert (output / name).stat().st_size > 0
