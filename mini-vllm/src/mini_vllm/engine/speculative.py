"""Speculative decoding with cached, batched target verification.

Draft-model proposals use rejection sampling with the p/q acceptance rule
and the positive residual p - q on rejection. Prompt lookup uses the same
rule with a point-mass proposal distribution. Both preserve the target
distribution under sampling and reproduce target-only greedy decoding.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

import torch

from mini_vllm.engine.generation import (
    GenerationEngine,
    GenerationResult,
    PromptTooLongError,
    _StopTracker,
)
from mini_vllm.engine.kv_cache import LegacyCache, cache_seq_len, from_legacy, slice_cache, to_legacy
from mini_vllm.engine.sampling import (
    SamplingParams,
    apply_repetition_penalty,
    apply_temperature,
    filter_top_k,
    filter_top_p,
    make_generator,
    sample_probabilities,
    sample_token,
)


@dataclass
class SpecStats:
    proposed: int = 0
    accepted: int = 0
    bonus: int = 0
    rounds: int = 0
    target_forwards: int = 0
    draft_forwards: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    def to_dict(self) -> dict:
        return {
            "proposed": self.proposed,
            "accepted": self.accepted,
            "bonus": self.bonus,
            "rounds": self.rounds,
            "target_forwards": self.target_forwards,
            "draft_forwards": self.draft_forwards,
            "acceptance_rate": round(self.acceptance_rate, 3),
        }


@dataclass
class _Sequence:
    prompt_ids: list[int]
    committed: list[int]
    lookahead: int
    generator: torch.Generator | None
    draft_generator: torch.Generator | None
    stats: SpecStats = field(default_factory=SpecStats)
    target_past: LegacyCache | None = None
    draft_past: LegacyCache | None = None


class SpeculativeEngine:
    """Verify fixed, adaptive, or prompt-lookup proposals in one target pass per round."""

    def __init__(
        self,
        target: GenerationEngine,
        draft: GenerationEngine | None,
        gamma: int = 4,
        *,
        adaptive: bool = False,
    ):
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")
        self.target = target
        self.draft = draft
        self.gamma = gamma
        self.adaptive = adaptive
        self.eos = target.tokenizer.eos_token_id
        if draft is not None:
            self._check_tokenizers(draft)

    def _check_tokenizers(self, draft: GenerationEngine) -> None:
        t, d = self.target.tokenizer, draft.tokenizer
        probe = "speculative decoding tokenizer probe"
        if (
            t.vocab_size != d.vocab_size
            or t.encode(probe) != d.encode(probe)
            or self.target.model.config.vocab_size != draft.model.config.vocab_size
        ):
            raise ValueError(
                "Draft and target must share a tokenizer and model vocabulary. "
                f"Got {self.target.lm.name} vs {draft.lm.name}."
            )

    @staticmethod
    def _forward(
        engine: GenerationEngine, tokens: list[int], past: LegacyCache | None, logits_count: int = 1
    ) -> tuple[LegacyCache, torch.Tensor]:
        """Return updated cache and the last logits_count rows."""
        device = engine.device
        past_len = cache_seq_len(past) if past is not None else 0
        out = engine.model(
            input_ids=torch.tensor([tokens], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, past_len + len(tokens)), dtype=torch.long, device=device),
            position_ids=torch.arange(past_len, past_len + len(tokens), device=device).unsqueeze(0),
            past_key_values=from_legacy(past),
            use_cache=True,
        )
        return to_legacy(out.past_key_values), out.logits[0, -logits_count:].float()

    @staticmethod
    def _context_ids(
        logits: torch.Tensor, params: SamplingParams, context: list[int]
    ) -> list[torch.Tensor] | None:
        if params.repetition_penalty != 1.0:
            return [torch.tensor(context, device=logits.device)]
        return None

    def _choose(
        self,
        row: torch.Tensor,
        params: SamplingParams,
        context: list[int],
        generator: torch.Generator | None,
    ) -> int:
        context_ids = self._context_ids(row, params, context)
        return int(sample_token(row.unsqueeze(0), params, context_ids, generator)[0])

    def _dist(
        self, row: torch.Tensor, params: SamplingParams, context: list[int]
    ) -> torch.Tensor:
        logits = row.unsqueeze(0)
        context_ids = self._context_ids(row, params, context)
        if context_ids is not None:
            logits = apply_repetition_penalty(logits, context_ids, params.repetition_penalty)
        logits = apply_temperature(logits, params.temperature)
        logits = filter_top_k(logits, params.top_k)
        logits = filter_top_p(logits, params.top_p)
        return torch.softmax(logits, dim=-1).squeeze(0)

    def _lookup_tokens(self, state: _Sequence, depth: int) -> list[int]:
        """Find the longest suffix (up to 3 tokens) with a continuation in the prompt."""
        prompt = state.prompt_ids
        for size in range(min(3, len(prompt) - 1), 0, -1):
            suffix = state.committed[-size:]
            for end in range(len(prompt) - 1, size - 1, -1):
                if prompt[end - size:end] == suffix:
                    tokens = prompt[end:end + depth]
                    if self.eos in tokens:
                        return tokens[:tokens.index(self.eos) + 1]
                    return tokens
        return []

    def _propose(
        self, state: _Sequence, params: SamplingParams, depth: int
    ) -> tuple[list[int], list[torch.Tensor | None]]:
        if self.draft is None:
            tokens = self._lookup_tokens(state, depth)
            return tokens, [None] * len(tokens)

        tokens: list[int] = []
        distributions: list[torch.Tensor | None] = []
        past = state.draft_past
        seen = cache_seq_len(past) if past is not None else 0
        feed = state.committed[seen:]
        for _ in range(depth):
            past, logits = self._forward(self.draft, feed, past)
            state.stats.draft_forwards += 1
            context = state.committed + tokens
            if params.greedy:
                token = self._choose(logits[-1], params, context, state.draft_generator)
                q = None
            else:
                q = self._dist(logits[-1], params, context)
                token = int(sample_probabilities(q, state.draft_generator)[0])
            tokens.append(token)
            distributions.append(q)
            if token == self.eos:
                break
            feed = [token]
        state.draft_past = past
        return tokens, distributions

    def _verify_token(
        self,
        token: int,
        q: torch.Tensor | None,
        row: torch.Tensor,
        params: SamplingParams,
        context: list[int],
        generator: torch.Generator | None,
    ) -> int:
        if params.greedy:
            return self._choose(row, params, context, generator)

        p = self._dist(row, params, context)
        rng_device = generator.device if generator is not None else p.device
        uniform = torch.rand((), device=rng_device, generator=generator).to(p.device)
        if q is None:  # Prompt lookup is deterministic, so q(token) = 1.
            if uniform < p[token]:
                return token
            residual = p.clone()
            residual[token] = 0
        else:
            q = q.to(p.device)
            if uniform * q[token] < p[token]:
                return token
            residual = (p - q).clamp_min(0)
        # Multinomial accepts unnormalized weights.
        return int(sample_probabilities(residual, generator)[0])

    def _round(self, state: _Sequence, params: SamplingParams, remaining: int) -> list[int]:
        depth = min(state.lookahead, remaining)
        proposals, q_rows = self._propose(state, params, depth)
        stats = state.stats
        stats.proposed += len(proposals)

        committed = state.committed
        past = state.target_past
        seen = cache_seq_len(past) if past is not None else 0
        past, logits = self._forward(
            self.target, committed[seen:] + proposals, past, logits_count=len(proposals) + 1
        )
        stats.target_forwards += 1

        tokens: list[int] = []
        replacement = None
        for token, q, row in zip(proposals, q_rows, logits[:-1]):
            chosen = self._verify_token(token, q, row, params, committed + tokens, state.generator)
            if chosen != token:
                replacement = chosen
                break
            tokens.append(token)
        accepted = len(tokens)

        if replacement is not None:
            tokens.append(replacement)
        elif accepted < remaining and (not tokens or tokens[-1] != self.eos):
            tokens.append(self._choose(logits[-1], params, committed + tokens, state.generator))
            stats.bonus += bool(proposals)

        stats.accepted += accepted
        keep = len(committed) + accepted
        state.target_past = slice_cache(past, keep)
        if state.draft_past is not None:
            state.draft_past = slice_cache(state.draft_past, keep)
        if self.adaptive:
            # Increase after a full round succeeds, shorten after early rejection.
            if accepted == depth:
                state.lookahead = min(10, state.lookahead + 1)
            else:
                state.lookahead = min(state.lookahead, accepted + 1)
        return tokens

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> tuple[GenerationResult, SpecStats]:
        started_at = perf_counter()
        if check_cancelled is not None:
            check_cancelled()
        params = params or SamplingParams()
        prompt_ids = self.target._encode_prompt(prompt, params.max_new_tokens)
        generator = make_generator(params.seed, self.target.device)
        draft_generator = generator
        if self.draft is not None:
            draft_limit = self.draft.lm.context_length
            if draft_limit is not None and len(prompt_ids) + params.max_new_tokens > draft_limit:
                raise PromptTooLongError(f"Prompt and generation exceed the draft context ({draft_limit} tokens).")
            if self.draft.device != self.target.device:
                draft_generator = make_generator(params.seed, self.draft.device)

        state = _Sequence(prompt_ids, list(prompt_ids), self.gamma, generator, draft_generator)
        generated: list[int] = []
        tracker = _StopTracker(stop=params.stop)
        finish_reason = "length"
        ttft_s = None
        while len(generated) < params.max_new_tokens and finish_reason != "stop":
            remaining = params.max_new_tokens - len(generated)
            if check_cancelled is not None:
                check_cancelled()
            state.stats.rounds += 1
            tokens = self._round(state, params, remaining)
            if ttft_s is None:
                ttft_s = perf_counter() - started_at
            for token in tokens:
                if token == self.eos:
                    finish_reason = "stop"
                    break
                generated.append(token)
                state.committed.append(token)
                tracker.update(self.target.tokenizer.decode(generated, skip_special_tokens=True))
                if tracker.hit:
                    finish_reason = "stop"
                    break

        result = GenerationResult(
            text=tracker.text,
            token_ids=generated,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(generated),
            finish_reason=finish_reason,
            latency_s=perf_counter() - started_at,
            ttft_s=ttft_s,
        )
        return result, state.stats
