"""Verify a two-branch draft tree in a single target forward pass."""

from __future__ import annotations

from dataclasses import replace

import torch

from mini_vllm.engine.generation import GenerationEngine
from mini_vllm.engine.kv_cache import cache_seq_len, from_legacy, slice_cache, to_legacy
from mini_vllm.engine.sampling import SamplingParams, apply_repetition_penalty
from mini_vllm.engine.speculative import SpeculativeEngine, _Sequence


class TreeSpeculativeEngine(SpeculativeEngine):
    """Fork at the draft's two best root tokens and extend each branch greedily."""

    def __init__(self, target: GenerationEngine, draft: GenerationEngine, gamma: int = 4):
        config = target.model.config
        if (
            config.model_type not in {"qwen3", "gpt2"}
            or config._attn_implementation not in {"sdpa", "eager"}
            or "sliding_attention" in (getattr(config, "layer_types", None) or ())
        ):
            raise ValueError(
                "Tree verification requires a Qwen3 or GPT-2 target with full SDPA or eager attention."
            )
        super().__init__(target, draft, gamma)

    def _draft_branches(
        self, state: _Sequence, params: SamplingParams, depth: int
    ) -> list[list[int]]:
        committed = state.committed
        seen = cache_seq_len(state.draft_past) if state.draft_past is not None else 0
        root_cache, rows = self._forward(self.draft, committed[seen:], state.draft_past)
        state.draft_past = root_cache
        state.stats.draft_forwards += 1
        root_logits = rows
        if params.repetition_penalty != 1.0:
            root_logits = apply_repetition_penalty(
                rows, [torch.tensor(committed, device=rows.device)], params.repetition_penalty
            )

        # Two paths share the root but each continuation has its own draft cache.
        root_tokens = root_logits[0].topk(min(2, root_logits.shape[-1])).indices.tolist()
        greedy_params = replace(params, temperature=0)
        limit = self.target.lm.context_length
        branches: list[list[int]] = []
        used = len(committed)
        for token in root_tokens:
            budget = depth if limit is None else min(depth, limit - used)
            if budget <= 0:
                break
            past = root_cache
            branch = [token]
            for _ in range(1, budget):
                if branch[-1] == self.eos:
                    break
                past, logits = self._forward(self.draft, branch[-1:], past)
                state.stats.draft_forwards += 1
                branch.append(self._choose(logits[-1], greedy_params, committed + branch, None))
            branches.append(branch)
            used += len(branch)
        return branches

    def _round(self, state: _Sequence, params: SamplingParams, remaining: int) -> list[int]:
        committed = state.committed
        prefix = len(committed)
        depth = min(state.lookahead, remaining)
        branches = self._draft_branches(state, params, depth)

        past = state.target_past
        seen = cache_seq_len(past) if past is not None else 0
        suffix = prefix - seen
        candidate_count = sum(map(len, branches))
        total = prefix + candidate_count
        device = self.target.device
        blocked = torch.finfo(self.target.lm.dtype).min
        # A query can read its committed prefix and its own branch ancestors.
        mask = torch.full(
            (suffix + candidate_count, total), blocked, dtype=self.target.lm.dtype, device=device
        )
        mask[:suffix, :seen] = 0
        mask[:suffix, seen:prefix].triu_(diagonal=1)
        mask[suffix:, :prefix] = 0

        positions = list(range(seen, prefix))
        feed = committed[seen:]
        children: list[dict[int, int]] = [{}]  # logit row 0 predicts the root
        for branch in branches:
            start = len(feed)
            end = start + len(branch)
            mask[start:end, seen + start:seen + end].triu_(diagonal=1)
            feed.extend(branch)
            positions.extend(range(prefix, prefix + len(branch)))
            parent = 0
            for token in branch:
                child = len(children)
                children[parent][token] = child
                children.append({})
                parent = child

        out = self.target.model(
            input_ids=torch.tensor([feed], dtype=torch.long, device=device),
            position_ids=torch.tensor([positions], dtype=torch.long, device=device),
            attention_mask=mask[None, None],
            past_key_values=from_legacy(past),
            use_cache=True,
        )
        stats = state.stats
        stats.target_forwards += 1
        stats.proposed += candidate_count
        logits = out.logits[0, suffix - 1:].float()

        # Sampling from the target at each visited node also samples the
        # replacement when no child matches, preserving the target distribution.
        node = 0
        chosen_positions: list[int] = []
        tokens: list[int] = []
        for _ in range(min(depth + 1, remaining)):
            token = self._choose(logits[node], params, committed + tokens, state.generator)
            tokens.append(token)
            child = children[node].get(token)
            if child is None:
                stats.bonus += node != 0 and not children[node]
                break
            node = child
            chosen_positions.append(prefix + node - 1)
            if token == self.eos:
                break

        stats.accepted += len(chosen_positions)
        past = to_legacy(out.past_key_values)
        if not chosen_positions or chosen_positions[0] == prefix:
            state.target_past = slice_cache(past, prefix + len(chosen_positions))
        else:
            keep = torch.tensor([*range(prefix), *chosen_positions], device=device)
            state.target_past = tuple((k.index_select(2, keep), v.index_select(2, keep)) for k, v in past)
        return tokens
