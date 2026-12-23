# SPDX-License-Identifier: Apache-2.0
import logging
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.cache.minimax_h3_fbc import first_block_cache_request
from sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn import (
    h3_prefix_tokens,
)

LOG = logging.getLogger(__name__)


@patch.dict(os.environ, {"SGLANG_FIRSTBLOCKCACHE_ENABLED": "true"})
class TestH3FirstBlockCache(unittest.TestCase):
    def test_inplace_and_switch(self):
        fl, ref = SimpleNamespace(), SimpleNamespace()
        blocks = [lambda x: x.mul_(2), lambda x: x.add_(7)]
        for model, tag in [(fl, "fl2va"), (ref, "ref2va"), (fl, "fl2va")]:
            starts = [10, 50] if model is ref else [10]
            packed = {"video_spans": [{"start": i} for i in starts]}
            with first_block_cache_request(model, tag, packed, LOG) as cache:
                self.assertEqual(h3_prefix_tokens.get(), starts[-1])
                for value in [100, 104, 108, 109]:
                    result = cache.run(blocks, torch.tensor([float(value)]), {})
                    self.assertEqual(result.item(), 2 * value + 7)
                    self.assertEqual(cache.tail.item(), 7)
                    self.assertEqual(cache.previous.item(), 100 if value <= 108 else 109)
                self.assertEqual(cache.reuse, 2)
            self.assertIsNone(model._h3_fbc)
            self.assertEqual(h3_prefix_tokens.get(), 0)

    def test_shape_change_and_cancel(self):
        model = SimpleNamespace()
        packed = {"video_spans": [{"start": 7}]}
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with first_block_cache_request(model, "fl2va", packed, LOG) as cache:
                for n in (1, 2):
                    cache.run([lambda x: x.add_(1)], torch.zeros(n), {})
                self.assertEqual(cache.reuse, 0)
                raise RuntimeError("cancel")
        self.assertIsNone(model._h3_fbc)
        self.assertIsNone(cache.tail)
        self.assertEqual(h3_prefix_tokens.get(), 0)
