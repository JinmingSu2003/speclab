"""Batch-size-one model benchmarks for SpecLab."""

from __future__ import annotations

import json
import random
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock
from time import perf_counter

import torch
from fastapi import HTTPException

from mini_vllm.engine.generation import GenerationEngine, GenerationResult, PromptTooLongError
from mini_vllm.engine.sampling import SamplingParams
from mini_vllm.engine.speculative import SpecStats, SpeculativeEngine
from mini_vllm.engine.tree_speculative import TreeSpeculativeEngine
from mini_vllm.server.schemas import (
    SpecLabBenchmarkRequest,
    SpecLabBenchmarkResponse,
    SpecLabConfig,
    SpecLabMethod,
    SpecLabResult,
)

DATASET_CATEGORIES = {"code": "代码补全", "summary": "摘要"}
DRAFT_METHODS = {"standard", "dynamic", "tree"}
DATASET_FILE = Path("data/prompts.jsonl")


def _matches_model(requested: str | None, configured: str) -> bool:
    return requested == configured or requested == Path(configured).name


@dataclass
class _Measurements:
    elapsed: float = 0
    tokens: int = 0
    ttft_s: float = 0
    proposed: int = 0
    accepted: int = 0

    def record(self, result: GenerationResult, elapsed: float, stats: SpecStats | None) -> None:
        self.elapsed += elapsed
        # SpecLab runs without stop strings, so a stop is a decoded EOS.
        self.tokens += result.completion_tokens + (result.finish_reason == "stop")
        self.ttft_s += result.ttft_s or 0
        if stats is not None:
            self.proposed += stats.proposed
            self.accepted += stats.accepted

    def result(self, method: SpecLabMethod, samples: int) -> SpecLabResult:
        return SpecLabResult(
            id=method,
            throughput=self.tokens / self.elapsed,
            ttft=1000 * self.ttft_s / samples,
            acceptance=None if method == "ar" else 100 * self.accepted / max(1, self.proposed),
        )


class SpecLabBenchmark:
    def __init__(
        self,
        target: GenerationEngine,
        draft: GenerationEngine | None,
        model_lock: AbstractContextManager,
        prompts_path: str | None,
    ) -> None:
        self.target = target
        self.draft = draft
        self.model_lock = model_lock
        self.prompts_path = prompts_path
        self._run_lock = Lock()

    def _prompts(self, config: SpecLabConfig) -> list[str]:
        if config.dataset == "custom":
            if not config.prompt.strip():
                raise HTTPException(422, "config.prompt must be non-empty for the custom dataset.")
            return [config.prompt] * config.samples

        if self.prompts_path is not None:
            path = Path(self.prompts_path)
        else:
            candidates = (DATASET_FILE, Path("..") / DATASET_FILE)
            path = next((path for path in candidates if path.is_file()), DATASET_FILE)

        category = DATASET_CATEGORIES.get(config.dataset)
        pool: list[str] = []
        try:
            with path.open(encoding="utf-8") as dataset:
                for line in dataset:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Expected a JSON object for each dataset row.")
                    if category is None or record.get("category") == category:
                        prompt = record.get("text")
                        if not isinstance(prompt, str) or not prompt.strip():
                            raise ValueError("Dataset rows must contain non-empty text.")
                        pool.append(prompt)
        except (OSError, ValueError) as exc:
            raise HTTPException(503, f"Cannot read the SpecLab dataset: {exc}") from exc
        if not pool:
            raise HTTPException(503, f"SpecLab dataset '{config.dataset}' is empty.")

        # Reshuffle each cycle when the requested sample count exceeds the dataset.
        rng = random.Random(config.seed)
        prompts: list[str] = []
        while len(prompts) < config.samples:
            rng.shuffle(pool)
            prompts.extend(pool[:config.samples - len(prompts)])
        return prompts

    def _engines(
        self, request: SpecLabBenchmarkRequest
    ) -> dict[SpecLabMethod, GenerationEngine | SpeculativeEngine]:
        if not _matches_model(request.target_model, self.target.lm.name):
            raise HTTPException(422, f"Loaded target model is {self.target.lm.name!r}.")
        needs_draft = DRAFT_METHODS.intersection(request.methods)
        if needs_draft:
            if self.draft is None:
                raise HTTPException(422, "Start mini-vLLM with --draft-model for standard, dynamic or tree.")
            if not _matches_model(request.draft_model, self.draft.lm.name):
                raise HTTPException(422, f"Loaded draft model is {self.draft.lm.name!r}.")
            if not self.draft.lm.supports_kv_cache:
                raise HTTPException(422, "The draft model must support KV caching.")
        if not self.target.lm.supports_kv_cache and any(method != "ar" for method in request.methods):
            raise HTTPException(422, "Speculative methods require a target model with KV caching.")

        engines: dict[SpecLabMethod, GenerationEngine | SpeculativeEngine] = {"ar": self.target}
        for method in request.methods:
            if method == "ar":
                continue
            draft = None if method == "ngram" else self.draft
            try:
                if method == "tree":
                    engines[method] = TreeSpeculativeEngine(self.target, draft, request.config.gamma)
                else:
                    engines[method] = SpeculativeEngine(
                        self.target, draft, request.config.gamma, adaptive=method == "dynamic"
                    )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        return engines

    def run(self, request: SpecLabBenchmarkRequest, cancelled: Event) -> SpecLabBenchmarkResponse:
        if not self._run_lock.acquire(blocking=False):
            raise HTTPException(409, "A SpecLab benchmark is already running.")

        def check_cancelled() -> None:
            if cancelled.is_set():
                raise HTTPException(499, "SpecLab benchmark client disconnected.")

        try:
            check_cancelled()
            engines = self._engines(request)
            prompts = self._prompts(request.config)
            base_params = SamplingParams(
                max_new_tokens=request.config.max_tokens,
                temperature=request.config.temperature,
                top_p=request.config.top_p,
            )
            measurements = {method: _Measurements() for method in engines}
            for index, prompt in enumerate(prompts):
                params = replace(base_params, seed=request.config.seed + index)
                for method, engine in engines.items():
                    check_cancelled()
                    with self.model_lock:
                        started = perf_counter()
                        if isinstance(engine, SpeculativeEngine):
                            result, stats = engine.generate(
                                prompt, params, check_cancelled=check_cancelled
                            )
                        else:
                            result = engine.generate(
                                prompt,
                                params,
                                use_kv_cache=engine.lm.supports_kv_cache,
                                check_cancelled=check_cancelled,
                            )
                            stats = None
                        if self.target.device.type == "cuda":
                            torch.cuda.synchronize(self.target.device)
                        elif self.target.device.type == "mps":
                            torch.mps.synchronize()
                        elapsed = perf_counter() - started
                    measurements[method].record(result, elapsed, stats)
            return SpecLabBenchmarkResponse(
                results=[
                    measurement.result(method, len(prompts))
                    for method, measurement in measurements.items()
                ]
            )
        except PromptTooLongError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            self._run_lock.release()
