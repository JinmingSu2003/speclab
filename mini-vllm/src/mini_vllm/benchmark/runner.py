"""Benchmark scenarios.

Every number this module reports is measured on the machine running it.
Scenarios use greedy decoding so repeated runs (and the KV cache comparison)
do identical work: we proved in tests that cached and uncached greedy
decoding produce the same tokens, which makes their timing directly
comparable.

Scenarios:
  latency      sequential requests through the engine; per-request stats
  kv_compare   same workload with the cache on and off; reports the speedup
  batch        static batch sizes vs throughput
  concurrency  same workload through the scheduler with 1 slot vs N slots,
               which isolates the continuous-batching gain
  prompt_sweep prefill cost as the prompt grows
"""

from __future__ import annotations

import csv
import os
import platform
import subprocess
import time
from pathlib import Path

import torch

from mini_vllm.engine.generation import GenerationEngine
from mini_vllm.engine.sampling import SamplingParams
from mini_vllm.engine.scheduler import Request, Scheduler
from mini_vllm.metrics.collector import percentile
from mini_vllm.metrics.storage import timestamp_slug

DEFAULT_PROMPTS = [
    "Explain what an inference engine does.",
    "Write a short product pitch for a greenhouse robot.",
    "What is the purpose of KV cache?",
    "Describe how transformers generate text one token at a time.",
    "Summarize why batching improves GPU utilization.",
]


def machine_info() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    import transformers

    info = {
        "platform": platform.platform(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        devices = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            devices.append(
                {
                    "index": idx,
                    "name": props.name,
                    "capability": f"{props.major}.{props.minor}",
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "multi_processor_count": props.multi_processor_count,
                }
            )
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_devices"] = devices
        info["cudnn"] = torch.backends.cudnn.version()
    return info


def _gpu_memory(device: torch.device) -> dict:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {}
    torch.cuda.synchronize(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(index)
    return {
        "device": index,
        "allocated_mb": round(torch.cuda.memory_allocated(index) / 1e6, 1),
        "reserved_mb": round(torch.cuda.memory_reserved(index) / 1e6, 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated(index) / 1e6, 1),
        "max_reserved_mb": round(torch.cuda.max_memory_reserved(index) / 1e6, 1),
        "free_mb": round(free / 1e6, 1),
        "total_mb": round(total / 1e6, 1),
    }


def _greedy(max_new_tokens: int) -> SamplingParams:
    return SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0)


def _stats(
    latencies_s: list[float],
    tokens: list[int],
    ttfts_s: list[float] | None = None,
) -> dict:
    ordered = sorted(latencies_s)
    total_tokens = sum(tokens)
    total_time = sum(latencies_s)
    out = {
        "runs": len(latencies_s),
        "total_tokens": total_tokens,
        "latency_s_avg": round(sum(ordered) / len(ordered), 4),
        "latency_s_p50": round(percentile(ordered, 0.50), 4),
        "latency_s_p95": round(percentile(ordered, 0.95), 4),
        "latency_s_p99": round(percentile(ordered, 0.99), 4),
        "throughput_tok_s": round(total_tokens / total_time, 2) if total_time else 0.0,
    }
    if ttfts_s:
        ttft_ordered = sorted(ttfts_s)
        out["ttft_s_avg"] = round(sum(ttft_ordered) / len(ttft_ordered), 4)
        out["ttft_s_p50"] = round(percentile(ttft_ordered, 0.50), 4)
        out["ttft_s_p95"] = round(percentile(ttft_ordered, 0.95), 4)
        out["ttft_s_p99"] = round(percentile(ttft_ordered, 0.99), 4)

        per_request_tpot_ms = []
        token_weighted_decode_s = 0.0
        token_weight = 0
        for latency, ttft, generated in zip(latencies_s, ttfts_s, tokens):
            denominator = max(generated - 1, 0)
            if denominator == 0:
                continue
            decode_s = max(latency - ttft, 0.0)
            per_request_tpot_ms.append((decode_s / denominator) * 1000.0)
            token_weighted_decode_s += decode_s
            token_weight += denominator
        if per_request_tpot_ms:
            out["tpot_ms_avg"] = round(sum(per_request_tpot_ms) / len(per_request_tpot_ms), 2)
            out["tpot_ms_p50"] = round(percentile(sorted(per_request_tpot_ms), 0.50), 2)
            out["tpot_ms_p95"] = round(percentile(sorted(per_request_tpot_ms), 0.95), 2)
            out["itl_ms"] = round((token_weighted_decode_s / token_weight) * 1000.0, 2)
    return out


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------


def run_latency(engine: GenerationEngine, requests: int, max_new_tokens: int) -> dict:
    latencies, tokens, ttfts = [], [], []
    for i in range(requests):
        prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
        result = engine.generate(prompt, _greedy(max_new_tokens))
        latencies.append(result.latency_s)
        tokens.append(result.completion_tokens)
        ttfts.append(result.prefill_s)
    return _stats(latencies, tokens, ttfts)


def run_kv_compare(engine: GenerationEngine, requests: int, max_new_tokens: int) -> dict:
    """The flagship comparison: identical greedy workloads, cache on vs off."""

    def measure(use_kv: bool) -> dict:
        latencies, tokens, ttfts = [], [], []
        for i in range(requests):
            prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
            result = engine.generate(prompt, _greedy(max_new_tokens), use_kv_cache=use_kv)
            latencies.append(result.latency_s)
            tokens.append(result.completion_tokens)
            ttfts.append(result.prefill_s)
        return _stats(latencies, tokens, ttfts)

    with_cache = measure(True)
    without_cache = measure(False)
    speedup = (
        without_cache["latency_s_avg"] / with_cache["latency_s_avg"]
        if with_cache["latency_s_avg"] > 0
        else 0.0
    )
    return {
        "with_kv_cache": with_cache,
        "without_kv_cache": without_cache,
        "speedup": round(speedup, 2),
    }


def run_batch(engine: GenerationEngine, batch_sizes: list[int], max_new_tokens: int) -> list[dict]:
    rows = []
    for size in batch_sizes:
        prompts = [DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)] for i in range(size)]
        start = time.perf_counter()
        results = engine.generate_batch(prompts, _greedy(max_new_tokens))
        elapsed = time.perf_counter() - start
        total_tokens = sum(r.completion_tokens for r in results)
        rows.append(
            {
                "batch_size": size,
                "latency_s": round(elapsed, 4),
                "total_tokens": total_tokens,
                "throughput_tok_s": round(total_tokens / elapsed, 2) if elapsed else 0.0,
            }
        )
    return rows


def run_concurrency(
    engine: GenerationEngine,
    requests: int,
    max_new_tokens: int,
    concurrency: int,
    cache_backend: str = "contiguous",
    block_size: int = 16,
    pool_blocks: int = 256,
    prefill_chunk_size: int = 0,
    prefix_caching: bool = False,
) -> dict:
    """Same request set, scheduler with 1 slot vs N slots."""

    def measure(slots: int) -> dict:
        scheduler = Scheduler(
            engine,
            max_batch_size=slots,
            cache_backend=cache_backend,
            block_size=block_size,
            pool_blocks=pool_blocks,
            prefill_chunk_size=prefill_chunk_size,
            enable_prefix_caching=prefix_caching,
        )
        reqs = [
            Request(
                prompt=DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)],
                params=_greedy(max_new_tokens),
            )
            for i in range(requests)
        ]
        start = time.perf_counter()
        for req in reqs:
            scheduler.submit(req)
        while scheduler.has_work():
            scheduler.step()
        elapsed = time.perf_counter() - start
        total_tokens = sum(len(r.generated) for r in reqs)
        latencies = sorted(r.finished_at - r.submitted_at for r in reqs)
        ttfts = sorted(r.ttft_s or 0.0 for r in reqs)
        per_request_tpot = []
        decode_time = 0.0
        decode_tokens = 0
        for req in reqs:
            generated = len(req.generated)
            if generated <= 1:
                continue
            req_decode = max((req.finished_at - req.submitted_at) - (req.ttft_s or 0.0), 0.0)
            per_request_tpot.append((req_decode / (generated - 1)) * 1000.0)
            decode_time += req_decode
            decode_tokens += generated - 1
        pool = scheduler.backend.memory_stats()
        return {
            "slots": slots,
            "cache_backend": cache_backend,
            "makespan_s": round(elapsed, 4),
            "total_tokens": total_tokens,
            "throughput_tok_s": round(total_tokens / elapsed, 2) if elapsed else 0.0,
            "latency_s_p50": round(percentile(latencies, 0.50), 4),
            "latency_s_p95": round(percentile(latencies, 0.95), 4),
            "latency_s_p99": round(percentile(latencies, 0.99), 4),
            "ttft_s_p50": round(percentile(ttfts, 0.50), 4),
            "ttft_s_p95": round(percentile(ttfts, 0.95), 4),
            "tpot_ms_avg": round(sum(per_request_tpot) / len(per_request_tpot), 2)
            if per_request_tpot
            else None,
            "itl_ms": round((decode_time / decode_tokens) * 1000.0, 2) if decode_tokens else None,
            "preemptions": scheduler.preemption_count,
            "pool_peak_blocks": max((tick.pool_used_blocks for tick in scheduler.ticks), default=0),
            "pool_utilization_peak": max(
                (tick.pool_utilization for tick in scheduler.ticks), default=0.0
            ),
            "prefix_hit_tokens": pool.get("prefix", {}).get("hit_tokens", 0),
        }

    sequential = measure(1)
    batched = measure(concurrency)
    speedup = sequential["makespan_s"] / batched["makespan_s"] if batched["makespan_s"] > 0 else 0.0
    return {"sequential": sequential, "batched": batched, "speedup": round(speedup, 2)}


def run_baselines(
    engine: GenerationEngine,
    requests: int,
    max_new_tokens: int,
    concurrency: int,
    cache_backend: str = "contiguous",
    block_size: int = 16,
    pool_blocks: int = 256,
    prefill_chunk_size: int = 0,
    prefix_caching: bool = False,
) -> list[dict]:
    """The three-baseline table: Hugging Face generate(), our engine without
    the KV cache, our engine with it, and the scheduler with batching. Same
    prompts, greedy decoding, so every row does identical work per request.
    TTFT for hf_generate is not separable (generate() is a black box), so
    that cell is reported as None."""
    prompts = [DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)] for i in range(requests)]
    rows: list[dict] = []

    def summarize(label, latencies, tokens, ttfts, makespan):
        ordered = sorted(latencies)
        total_tokens = sum(tokens)
        return {
            "baseline": label,
            "ttft_ms_p50": round(percentile(sorted(ttfts), 0.5) * 1000, 1) if ttfts else None,
            "ttft_ms_p95": round(percentile(sorted(ttfts), 0.95) * 1000, 1) if ttfts else None,
            "latency_s_avg": round(sum(ordered) / len(ordered), 4),
            "latency_s_p95": round(percentile(ordered, 0.95), 4),
            "latency_s_p99": round(percentile(ordered, 0.99), 4),
            "tok_s_per_request": round(total_tokens / sum(latencies), 2),
            "throughput_tok_s": round(total_tokens / makespan, 2),
        }

    # 1) Hugging Face model.generate() reference (its own cache enabled)
    lat, toks = [], []
    start = time.perf_counter()
    for p in prompts:
        r = engine.generate_hf(p, _greedy(max_new_tokens))
        lat.append(r.latency_s)
        toks.append(r.completion_tokens)
    rows.append(summarize("hf_generate", lat, toks, [], time.perf_counter() - start))

    # 2) our loop, no KV cache (the O(T^2) floor)
    lat, toks, ttfts = [], [], []
    start = time.perf_counter()
    for p in prompts:
        r = engine.generate(p, _greedy(max_new_tokens), use_kv_cache=False)
        lat.append(r.latency_s)
        toks.append(r.completion_tokens)
        ttfts.append(r.prefill_s)
    rows.append(summarize("mini_vllm_no_cache", lat, toks, ttfts, time.perf_counter() - start))

    # 3) our loop with the KV cache
    lat, toks, ttfts = [], [], []
    start = time.perf_counter()
    for p in prompts:
        r = engine.generate(p, _greedy(max_new_tokens))
        lat.append(r.latency_s)
        toks.append(r.completion_tokens)
        ttfts.append(r.prefill_s)
    rows.append(summarize("mini_vllm_cached", lat, toks, ttfts, time.perf_counter() - start))

    # 4) the scheduler with continuous batching, all requests at once
    scheduler = Scheduler(
        engine,
        max_batch_size=concurrency,
        cache_backend=cache_backend,
        block_size=block_size,
        pool_blocks=pool_blocks,
        prefill_chunk_size=prefill_chunk_size,
        enable_prefix_caching=prefix_caching,
    )
    reqs = [Request(prompt=p, params=_greedy(max_new_tokens)) for p in prompts]
    start = time.perf_counter()
    for r in reqs:
        scheduler.submit(r)
    while scheduler.has_work():
        scheduler.step()
    makespan = time.perf_counter() - start
    lat = [r.finished_at - r.submitted_at for r in reqs]
    toks = [len(r.generated) for r in reqs]
    ttfts = [r.ttft_s or 0.0 for r in reqs]
    rows.append(summarize(f"mini_vllm_batched_x{concurrency}", lat, toks, ttfts, makespan))
    return rows


def run_speculative(
    engine: GenerationEngine, draft_name: str, requests: int, max_new_tokens: int, gamma: int
) -> dict:
    """Speculative decoding vs plain target decoding, greedy (so the outputs
    are provably identical and the timing comparison is fair)."""
    from mini_vllm.engine.model_loader import load_model
    from mini_vllm.engine.speculative import SpeculativeEngine

    draft = GenerationEngine(load_model(draft_name, device=str(engine.device), dtype="float32"))
    spec = SpeculativeEngine(target=engine, draft=draft, gamma=gamma)

    plain_lat, plain_toks = [], []
    spec_lat, spec_toks = [], []
    acceptance, forwards = [], []
    for i in range(requests):
        prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
        plain = engine.generate(prompt, _greedy(max_new_tokens))
        plain_lat.append(plain.latency_s)
        plain_toks.append(plain.completion_tokens)
        result, stats = spec.generate(prompt, _greedy(max_new_tokens))
        assert result.token_ids == plain.token_ids, "speculative output diverged from target"
        spec_lat.append(result.latency_s)
        spec_toks.append(result.completion_tokens)
        acceptance.append(stats.acceptance_rate)
        forwards.append(stats.target_forwards)

    plain = _stats(plain_lat, plain_toks)
    speculative = _stats(spec_lat, spec_toks)
    return {
        "draft": draft_name,
        "gamma": gamma,
        "plain_target": plain,
        "speculative": speculative,
        "acceptance_rate": round(sum(acceptance) / len(acceptance), 3),
        "avg_target_forwards_per_request": round(sum(forwards) / len(forwards), 1),
        "speedup": round(plain["latency_s_avg"] / speculative["latency_s_avg"], 2)
        if speculative["latency_s_avg"] > 0
        else 0.0,
    }


def run_quantize_compare(model_name: str, requests: int, max_new_tokens: int) -> dict:
    """fp32 vs dynamic int8 on CPU: speed, checkpoint size, and how much the
    greedy output actually changes (token agreement)."""
    from mini_vllm.engine.model_loader import load_model
    from mini_vllm.engine.quantize import state_dict_bytes

    variants: dict[str, dict] = {}
    outputs: dict[str, list[list[int]]] = {}
    for label, quantize in (("float32", None), ("int8", "int8")):
        loaded = load_model(model_name, device="cpu", dtype="float32", quantize=quantize)
        engine = GenerationEngine(loaded)
        engine.generate(DEFAULT_PROMPTS[0], _greedy(8))  # warmup
        latencies, tokens, outs = [], [], []
        for i in range(requests):
            prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
            result = engine.generate(prompt, _greedy(max_new_tokens))
            latencies.append(result.latency_s)
            tokens.append(result.completion_tokens)
            outs.append(result.token_ids)
        variants[label] = {
            **_stats(latencies, tokens),
            "checkpoint_mb": round(state_dict_bytes(loaded.model) / 1e6, 1),
        }
        outputs[label] = outs

    agreements = []
    for fp32_ids, int8_ids in zip(outputs["float32"], outputs["int8"]):
        longest = max(len(fp32_ids), len(int8_ids), 1)
        matches = sum(a == b for a, b in zip(fp32_ids, int8_ids))
        agreements.append(matches / longest)
    speedup = (
        variants["float32"]["latency_s_avg"] / variants["int8"]["latency_s_avg"]
        if variants["int8"]["latency_s_avg"] > 0
        else 0.0
    )
    return {
        "float32": variants["float32"],
        "int8": variants["int8"],
        "speedup": round(speedup, 2),
        "token_agreement": round(sum(agreements) / len(agreements), 3),
    }


def run_prompt_sweep(
    engine: GenerationEngine, prompt_lengths: list[int], max_new_tokens: int
) -> list[dict]:
    base_ids = engine.tokenizer.encode(" ".join(DEFAULT_PROMPTS) * 30)
    rows = []
    for length in prompt_lengths:
        prompt = engine.tokenizer.decode(base_ids[:length])
        result = engine.generate(prompt, _greedy(max_new_tokens))
        decode_tok_s = result.completion_tokens / result.decode_s if result.decode_s > 0 else 0.0
        rows.append(
            {
                "prompt_tokens": result.prompt_tokens,
                "prefill_ms": round(result.prefill_s * 1000, 1),
                "decode_tok_s": round(decode_tok_s, 2),
                "latency_s": round(result.latency_s, 4),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def run_benchmark(
    engine: GenerationEngine,
    requests: int = 10,
    max_new_tokens: int = 64,
    concurrency: int = 4,
    compare_kv_cache: bool = True,
    batch_sizes: list[int] | None = None,
    prompt_lengths: list[int] | None = None,
    compare_quantize: bool = False,
    baselines: bool = False,
    speculative_draft: str | None = None,
    gamma: int = 4,
    cache_backend: str = "contiguous",
    block_size: int = 16,
    pool_blocks: int = 256,
    prefill_chunk_size: int = 0,
    prefix_caching: bool = False,
    on_progress=None,
) -> dict:
    def progress(label: str) -> None:
        if on_progress:
            on_progress(label)

    report: dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": engine.lm.name,
        "device": engine.lm.device_name,
        "dtype": str(engine.lm.dtype).removeprefix("torch."),
        "settings": {
            "requests": requests,
            "max_new_tokens": max_new_tokens,
            "concurrency": concurrency,
            "cache_backend": cache_backend,
            "block_size": block_size,
            "pool_blocks": pool_blocks,
            "prefill_chunk_size": prefill_chunk_size,
            "prefix_caching": prefix_caching,
        },
        "machine": machine_info(),
    }

    progress("warmup")
    engine.generate(DEFAULT_PROMPTS[0], _greedy(8))  # first call pays one-off costs
    report["gpu_memory_after_warmup"] = _gpu_memory(engine.device)

    progress("single-request latency")
    report["latency"] = run_latency(engine, requests, max_new_tokens)

    if compare_kv_cache:
        progress("KV cache on/off comparison")
        kv_requests = max(min(requests, 5), 2)  # the no-cache path is slow by design
        report["kv_cache"] = run_kv_compare(engine, kv_requests, max_new_tokens)

    progress("static batch throughput")
    report["batch"] = run_batch(engine, batch_sizes or [1, 2, 4, 8], max_new_tokens)

    if concurrency > 1:
        progress("continuous batching (scheduler) comparison")
        report["concurrency"] = run_concurrency(
            engine,
            requests,
            max_new_tokens,
            concurrency,
            cache_backend=cache_backend,
            block_size=block_size,
            pool_blocks=pool_blocks,
            prefill_chunk_size=prefill_chunk_size,
            prefix_caching=prefix_caching,
        )

    if prompt_lengths:
        progress("prompt length sweep")
        report["prompt_sweep"] = run_prompt_sweep(engine, prompt_lengths, max_new_tokens)

    if compare_quantize and engine.device.type == "cpu":
        progress("int8 quantization comparison")
        q_requests = max(min(requests, 5), 2)
        report["quantization"] = run_quantize_compare(engine.lm.name, q_requests, max_new_tokens)

    if baselines:
        progress("three-baseline comparison")
        report["baselines"] = run_baselines(
            engine,
            requests,
            max_new_tokens,
            concurrency,
            cache_backend=cache_backend,
            block_size=block_size,
            pool_blocks=pool_blocks,
            prefill_chunk_size=prefill_chunk_size,
            prefix_caching=prefix_caching,
        )

    if speculative_draft:
        progress(f"speculative decoding ({speculative_draft} drafting)")
        s_requests = max(min(requests, 5), 2)
        report["speculative"] = run_speculative(
            engine, speculative_draft, s_requests, max_new_tokens, gamma
        )

    report["gpu_memory_final"] = _gpu_memory(engine.device)
    return report


def save_results(report: dict, out_dir: str | Path = "benchmarks/results") -> tuple[Path, Path]:
    """Write the full JSON plus a flat CSV of every measured row."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = timestamp_slug()
    json_path = out_dir / f"bench-{slug}.json"
    csv_path = out_dir / f"bench-{slug}.csv"

    import json as _json

    json_path.write_text(_json.dumps(report, indent=2))

    rows: list[dict] = []

    def add(scenario: str, label: str, data: dict) -> None:
        rows.append({"scenario": scenario, "label": label, **data})

    add("latency", "sequential", report["latency"])
    if "kv_cache" in report:
        add("kv_cache", "with_cache", report["kv_cache"]["with_kv_cache"])
        add("kv_cache", "without_cache", report["kv_cache"]["without_kv_cache"])
        add("kv_cache", "speedup", {"speedup": report["kv_cache"]["speedup"]})
    for row in report.get("batch", []):
        add("batch", f"batch_{row['batch_size']}", row)
    if "concurrency" in report:
        add("concurrency", "sequential", report["concurrency"]["sequential"])
        add("concurrency", "batched", report["concurrency"]["batched"])
        add("concurrency", "speedup", {"speedup": report["concurrency"]["speedup"]})
    for row in report.get("prompt_sweep", []):
        add("prompt_sweep", f"prompt_{row['prompt_tokens']}", row)
    if "quantization" in report:
        add("quantization", "float32", report["quantization"]["float32"])
        add("quantization", "int8", report["quantization"]["int8"])
        add(
            "quantization",
            "summary",
            {
                "speedup": report["quantization"]["speedup"],
                "token_agreement": report["quantization"]["token_agreement"],
            },
        )
    for row in report.get("baselines", []):
        add("baselines", row["baseline"], row)
    if "speculative" in report:
        add("speculative", "plain_target", report["speculative"]["plain_target"])
        add("speculative", "speculative", report["speculative"]["speculative"])
        add(
            "speculative",
            "summary",
            {
                "speedup": report["speculative"]["speedup"],
                "acceptance_rate": report["speculative"]["acceptance_rate"],
            },
        )

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path
