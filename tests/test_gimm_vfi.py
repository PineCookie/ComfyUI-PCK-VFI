"""Regression checks for the full-resolution GIMM decoder."""
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent.parent), str(ROOT.parent)]
gimm = importlib.import_module(f"{ROOT.name}.gimm_vfi.model")
nodes = importlib.import_module(f"{ROOT.name}.nodes")


class DownloadTest(unittest.TestCase):
    def test_missing_content_length_and_failed_downloads(self):
        name = next(iter(nodes.DOWNLOADABLE))
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(nodes.folder_paths, "get_folder_paths", return_value=[tmp]), \
             patch.object(nodes.requests, "get") as get, \
             patch.object(nodes, "GIMM_SIZE", 4), \
             patch.dict(nodes.DOWNLOADABLE, {name: hashlib.sha256(b"data").hexdigest()}):
            response = get.return_value.__enter__.return_value
            response.headers = {}
            root = Path(tmp)
            for chunks, error in [([b"da"], ValueError), ([b"xxxx"], RuntimeError)]:
                response.iter_content.return_value = chunks
                with self.assertRaises(error):
                    nodes.download_model(name)
                self.assertEqual(list(root.iterdir()), [])
            response.iter_content.return_value = [b"da", b"ta"]
            path = nodes.download_model(name)
            self.assertEqual(Path(path).read_bytes(), b"data")
            self.assertEqual(list(root.iterdir()), [Path(path)])


class DecoderTest(unittest.TestCase):
    @torch.inference_mode()
    def test_zero_motion_is_finite(self):
        model = gimm.GIMMVFI()
        frame = {key: torch.zeros(1, 1, 2, 2) for key in ("fmap", "fproj", "net", "inp")}
        flows = torch.zeros(2, 2, 16, 16)
        with patch.object(gimm, "corr_pyramids", return_value=[]), \
             patch.object(model.flow_estimator, "forward", return_value=flows), \
             patch.object(model, "splat_weights", return_value=torch.ones_like(flows[:, :1])), \
             patch.object(model.cnn_encoder, "forward", side_effect=lambda x: x):
            pair = model.encode_pair(frame, frame)
        self.assertEqual(pair["flow_max"].item(), 0)
        torch.testing.assert_close(pair["latents"], torch.full_like(flows, 0.5))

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
