"""Run from the plugin directory with ComfyUI's Python: python -m unittest discover -s tests."""

import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent.parent), str(ROOT.parent)]
model = importlib.import_module(f"{ROOT.name}.bim_vfi.model")
converter = importlib.import_module(f"{ROOT.name}.scripts.convert_bim_vfi")
WEIGHTS = ROOT.parent.parent / "models/interpolation/bim-vfi/bim_vfi.safetensors"


class BiMVFITest(unittest.TestCase):
    def test_reject_before_deserialization(self):
        src = Mock()
        src.read_bytes.return_value = b"invalid checkpoint"
        with patch.object(torch, "load") as load:
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                converter.read_weights(src)
            load.assert_not_called()

    def test_padded_memory(self):
        net = model.BiMVFI()
        for shape, depth, expected in [
            ((256, 256), 7, (512, 512)),
            ((1080, 1920), 6, (1152, 1920)),
            ((129, 257), 3, (144, 272)),
        ]:
            self.assertEqual(model.padded_size(shape, depth), expected)
            for dtype, budget in [(torch.bfloat16, 1500), (torch.float32, 1900)]:
                net.bimfn.correlation_dtype = dtype
                self.assertEqual(net.memory_used_forward(shape, torch.float16, depth),
                                 expected[0] * expected[1] * budget)

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "needs CUDA and BiM-VFI weights")
    @torch.inference_mode()
    def test_independent_frames_and_fade(self):
        net = model.BiMVFI()
        net.load_state_dict(load_file(str(WEIGHTS)))
        net.eval().half().cuda()
        black = torch.zeros(1, 3, 129, 193, device="cuda")
        white = torch.ones_like(black)
        middle = torch.rand_like(black)
        left, right = net.encode_frame(black, 3), net.encode_frame(white, 3)
        cached = net.encode_frame(middle, 3)
        for value in (0.25, 0.75):
            t = torch.tensor([value], device="cuda")
            fade = net((left, right), t)
            torch.testing.assert_close(fade, torch.full_like(black, value), atol=1e-5, rtol=0)
            self.assertTrue(net((left, cached), t).isfinite().all())
            torch.testing.assert_close(net((cached, right), t), net((net.encode_frame(middle, 3), right), t))

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "needs CUDA and BiM-VFI weights")
    @torch.inference_mode()
    def test_sparse_frame(self):
        net = model.BiMVFI()
        net.load_state_dict(load_file(str(WEIGHTS)))
        net.eval().half().cuda()
        image = torch.zeros(1, 3, 720, 1280, device="cuda")
        image[0, 0, 360, 640] = 1
        pair = net.encode_pair(image, image, 5)
        for dtype in [torch.float32, torch.bfloat16]:
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            with self.subTest(dtype=dtype):
                net.bimfn.correlation_dtype = dtype
                result = net(pair, torch.tensor([0.5], device="cuda"))
                self.assertTrue(result.isfinite().all())
                self.assertEqual(result.shape, image.shape)
