"""Observation adapter for the pinned nano-vLLM engine."""
import atexit
import importlib.metadata
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Step:
    # Both timestamps use the replay clock and are absolute seconds.
    start: float
    visible: float
    phase: str
    participants: dict[int, int]
    emitted: dict[int, int]
    finished: list[tuple[int, list[int]]]
    free_before_postprocess: int | None = None
    free_after_postprocess: int | None = None
    total_blocks: int | None = None


def cache_state(engine):
    blocks = engine.scheduler.block_manager
    return {"free_blocks": len(blocks.free_block_ids), "total_blocks": len(blocks.blocks)}


class NanoAdapter:
    def __init__(self, engine, sampling_params, temperature):
        self.engine = engine
        self.sampling_params = sampling_params
        self.temperature = temperature

    def enqueue(self, request):
        queue = self.engine.scheduler.waiting
        count = len(queue)
        self.engine.add_request(
            list(request.token_ids),
            self.sampling_params(
                temperature=self.temperature,
                max_tokens=request.max_output_tokens,
                ignore_eos=request.ignore_eos,
            ),
        )
        if len(queue) != count + 1:
            raise RuntimeError("add_request did not enqueue exactly one sequence")
        return queue[-1].seq_id

    def is_idle(self):
        return self.engine.is_finished()

    def cache(self):
        return cache_state(self.engine)

    def step(self, clock):
        scheduler = self.engine.scheduler
        original = scheduler.postprocess
        observation = None

        def observe(seqs, token_ids, is_prefill):
            nonlocal observation
            if observation is not None or len(seqs) != len(token_ids):
                raise RuntimeError("Unexpected postprocess call")
            before = [seq.num_completion_tokens for seq in seqs]
            participants = {seq.seq_id: seq.num_scheduled_tokens for seq in seqs}
            cache_before = self.cache()
            original(seqs, token_ids, is_prefill)
            visible = clock()
            emitted = {}
            for seq, count in zip(seqs, before):
                delta = seq.num_completion_tokens - count
                if delta == 1:
                    emitted[seq.seq_id] = seq.last_token
                elif delta != 0:
                    raise RuntimeError(f"Unexpected completion count change: {delta}")
            observation = Step(
                start, visible, "prefill" if is_prefill else "decode",
                participants, emitted, [],
                cache_before["free_blocks"], self.cache()["free_blocks"],
                cache_before["total_blocks"],
            )

        scheduler.postprocess = observe
        try:
            start = clock()
            finished, signed_tokens = self.engine.step()
        finally:
            del scheduler.postprocess
        if observation is None:
            raise RuntimeError("step did not call postprocess")
        expected_tokens = sum(observation.participants.values())
        expected_signed = expected_tokens if observation.phase == "prefill" else -expected_tokens
        if signed_tokens != expected_signed:
            raise RuntimeError("Observed token budget disagrees with step return")
        observation.finished = finished
        return observation


def verify_upstream(expected_sha):
    dist = importlib.metadata.distribution("nano-vllm")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != expected_sha:
        raise ValueError(f"Install nano-vllm from the pinned Git SHA {expected_sha}")


@contextmanager
def open_engine(config, model_path):
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one NVIDIA GPU with CUDA_VISIBLE_DEVICES")
    verify_upstream(config["upstream_sha"])

    from nanovllm.engine.llm_engine import LLMEngine
    from nanovllm.sampling_params import SamplingParams

    torch.manual_seed(config["seed"])
    engine = LLMEngine(str(Path(model_path).resolve()), **config["engine"])
    # This round owns the engine and closes it even when replay raises.
    atexit.unregister(engine.exit)
    try:
        yield NanoAdapter(engine, SamplingParams, config["temperature"]), torch
    finally:
        engine.exit()
