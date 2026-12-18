"""Regression checks for the full-resolution GIMM decoder."""
import importlib
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent.parent), str(ROOT.parent)]
gimm = importlib.import_module(f"{ROOT.name}.gimm_vfi.model")


class DecoderTest(unittest.TestCase):
    @torch.inference_mode()
    def test_residual_preserves_input_and_matches_concatenation(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            block = gimm.ResBlock(16, 4, operations=torch.nn).eval()
            x = torch.randn(2, 16, 9, 13).to(memory_format=torch.channels_last)
        original = x.clone()
        out = block.conv1(x)
        out = block.conv3(torch.cat([out[:, :-4], block.conv2(out[:, -4:])], dim=1))
        out = block.conv5(torch.cat([out[:, :-4], block.conv4(out[:, -4:])], dim=1))
        expected = block.prelu(x + out)
        actual = block(x)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(block(x.contiguous()), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_fp16_feature_order_and_strides(self):
        features = [torch.randn(2, c, 17, 23, device="cuda", dtype=torch.float16)
                    for c in (128, 64, 64, 2, 2, 1)]
        image = torch.rand(1, 17, 23, 3, device="cuda", dtype=torch.float16).movedim(-1, 1)
        features.extend([image.expand(2, -1, -1, -1)] * 4)
        x = gimm._decoder_input(features)
        self.assertTrue(x.is_contiguous(memory_format=torch.channels_last))
        torch.testing.assert_close(x, torch.cat(features, dim=1), atol=0, rtol=0)
