"""Create and verify paired, tokenizer-backed S/M request traces."""
import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

WORDS = """
alder amber anchor apple arch ash atlas aurora autumn bay birch breeze brook
cedar cliff cloud copper cove creek dawn delta dune fern field fir flame flint
forest frost garden glade gold gravel grove harbor hazel heath hill honey
island ivory jade lake larch leaf light lily maple marsh meadow mica mint
mist moss oak olive opal orchard palm pearl pebble pine plum pond poplar
quartz rain reed ridge river robin rock rose sage salt sand sea seed shore
silver sky slate snow spring spruce star stone stream sun thyme trail valley
violet wave wheat willow wind winter wood
""".split()


@dataclass(frozen=True)
class Request:
    request_id: str
    role: str
    arrival_ms: float
    token_ids: tuple[int, ...]
    max_output_tokens: int
    ignore_eos: bool = True

    def record(self, scenario):
        return {
            "request_id": self.request_id,
            "scenario": scenario,
            "role": self.role,
            "arrival_ms": self.arrival_ms,
            "input_tokens": len(self.token_ids),
            "token_ids": list(self.token_ids),
            "max_output_tokens": self.max_output_tokens,
            "ignore_eos": self.ignore_eos,
        }


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def tokenizer_at(config, path=None):
    from tokenizers import Tokenizer

    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            config["model_id"], "tokenizer.json", revision=config["model_revision"]
        )
    digest = sha256_file(path)
    if digest != config["tokenizer_sha256"]:
        raise ValueError("tokenizer.json does not match the pinned model revision")
    return Tokenizer.from_file(str(path))


def make_workloads(config, encode):
    scenarios = config["scenarios"]
    short = scenarios["S"]["short"]
    long = scenarios["M"]["long"]
    if scenarios["M"]["reuse_short_from"] != "S":
        raise ValueError("M must reuse S short requests")
    if type(short["count"]) is not int or not 1 <= short["count"] < len(WORDS):
        raise ValueError(f"short.count must be in [1, {len(WORDS) - 1}]")

    rng = random.Random(config["seed"])
    prefixes = rng.sample(WORDS, short["count"] + 1)

    def make(request_id, role, spec, prefix):
        count = spec["input_tokens"]
        limit = spec["max_output_tokens"]
        arrival = spec["arrival_ms"]
        if type(count) is not int or type(limit) is not int or min(count, limit) < 1:
            raise ValueError("Input and output token counts must be positive integers")
        if not math.isfinite(arrival) or arrival < 0:
            raise ValueError("Arrival offsets must be finite and nonnegative")
        if count + limit > config["engine"]["max_model_len"]:
            raise ValueError(f"{request_id} exceeds max_model_len")

        words = rng.choices(WORDS, k=count * 2)
        ids = tuple(encode(" ".join([prefix, *words]))[:count])
        if len(ids) != count:
            raise ValueError(f"Tokenizer produced too few tokens for {request_id}")
        return Request(request_id, role, arrival, ids, limit)

    short_requests = [
        make(f"short-{index:02d}", "short", short, prefix)
        for index, prefix in enumerate(prefixes[:-1], start=1)
    ]
    long_request = make("long-01", "long", long, prefixes[-1])
    mixed = [*short_requests, long_request]
    if len({req.token_ids[0] for req in mixed}) != len(mixed):
        raise ValueError("Request prefixes must start with distinct token IDs")
    return {"S": short_requests, "M": mixed}


def trace_records(workloads):
    return {
        scenario: [request.record(scenario) for request in requests]
        for scenario, requests in workloads.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stage01.json"))
    parser.add_argument("--out", type=Path, default=Path("workloads/stage01"))
    parser.add_argument("--tokenizer", type=Path, help="Local pinned tokenizer.json (offline)")
    args = parser.parse_args()
    config = read_json(args.config)
    tokenizer = tokenizer_at(config, args.tokenizer)
    records = trace_records(
        make_workloads(config, lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for scenario, rows in records.items():
        path = args.out / f"{scenario}.json"
        write_json(path, rows)
        print(f"{path}: {len(rows)} requests")


if __name__ == "__main__":
    main()
