# SPDX-License-Identifier: Apache-2.0
"""Sol Engine A100 FirstBlockCache for one MiniMax H3 video request."""

import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

_THRESHOLD = 0.08


def _relative_l1(current, previous):
    totals = torch.stack((
        (current - previous).abs().sum(dtype=torch.float32),
        previous.abs().sum(dtype=torch.float32),
    ))
    if dist.is_initialized() and dist.get_world_size() > 1:
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_dit_group,
        )

        dist.all_reduce(totals, group=get_dit_group())
    return (totals[0] / totals[1].clamp_min(1e-8)).item()


class FirstBlockCache:
    def __init__(self):
        self.previous = self.tail = None
        self.calls = self.reuse = 0

    def run(self, blocks, hidden, kwargs):
        # H3's fused blocks may overwrite both inputs in place.
        self.calls += 1
        original = hidden.detach().clone()
        head = blocks[0](hidden, **kwargs)
        residual = (head - original).detach()
        del original
        if (
            self.previous is not None
            and self.previous.shape == residual.shape
            and _relative_l1(residual, self.previous) <= _THRESHOLD
        ):
            self.reuse += 1
            return head + self.tail

        self.previous = residual
        self.tail = None
        snapshot = head.detach().clone()
        hidden = head
        for block in blocks[1:]:
            hidden = block(hidden, **kwargs)
        self.tail = (hidden - snapshot).detach()
        return hidden


@contextmanager
def first_block_cache_request(model, variant, packed, logger):
    if os.getenv("SGLANG_FIRSTBLOCKCACHE_ENABLED", "").lower() not in ("true", "1"):
        yield
        return
    from sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn import (
        h3_prefix_tokens,
    )

    # The target video follows all reference spans and target audio.
    token = h3_prefix_tokens.set(int(packed["video_spans"][-1]["start"]))
    cache = FirstBlockCache()
    model._h3_fbc = cache
    try:
        yield cache
    finally:
        h3_prefix_tokens.reset(token)
        model._h3_fbc = None
        cache.previous = cache.tail = None
        logger.info(
            "FirstBlockCache %s calls=%d compute=%d reuse=%d",
            variant, cache.calls, cache.calls - cache.reuse, cache.reuse,
        )
