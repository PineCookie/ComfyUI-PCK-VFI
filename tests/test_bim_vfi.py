"""Run from the plugin directory with ComfyUI's Python: python -m unittest discover -s tests."""

import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent.parent), str(ROOT.parent)]
model = importlib.import_module(f"{ROOT.name}.bim_vfi.model")
converter = importlib.import_module(f"{ROOT.name}.scripts.convert_bim_vfi")
nodes = importlib.import_module(f"{ROOT.name}.nodes")
WEIGHTS = ROOT.parent.parent / "models/interpolation/bim-vfi/bim_vfi.safetensors"


class BiMInstallTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folders = patch.dict(nodes.folder_paths.folder_names_and_paths,
                             {"bim_vfi": ([tmp.name], {".safetensors", ".pth"})})
        folders.start()
        self.addCleanup(folders.stop)
        request = patch.object(nodes.requests, "get")
        self.get = request.start()
        self.addCleanup(request.stop)
        self.response = self.get.return_value.__enter__.return_value
        self.response.headers = {}
        self.response.iter_content.return_value = [b"test", b"data"]

    def test_download_once(self):
        with patch.object(nodes.folder_paths, "get_filename_list", return_value=[]):
            self.assertEqual(nodes.BiMVFILoader.define_schema().inputs[0].options, [nodes.BIM_MODEL])
        self.get.assert_not_called()
        sd = {"test": torch.ones(1)}
        with patch.object(nodes, "BIM_SIZE", 8), patch.object(converter, "read_weights", return_value=sd) as read:
            path = nodes._bim_path(nodes.BIM_MODEL)
            self.assertEqual(nodes._bim_path(nodes.BIM_MODEL), path)
            read.assert_called_once_with(b"testdata")
        self.get.assert_called_once_with(nodes.BIM_URL, stream=True, timeout=60)
        torch.testing.assert_close(load_file(path), sd)
        self.assertEqual(list(self.root.iterdir()), [Path(path)])

    def test_local_source_and_failed_write(self):
        src = self.root / nodes.BIM_SOURCE
        src.write_bytes(b"testdata")
        with patch.object(converter, "read_weights", return_value={"test": torch.ones(1)}), \
             patch.object(converter, "save_file", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                nodes._bim_path(nodes.BIM_MODEL)
        self.assertEqual(list(self.root.iterdir()), [src])
        self.assertEqual(src.read_bytes(), b"testdata")
        with self.assertRaises(FileNotFoundError):
            nodes._bim_path("missing.safetensors")
        self.get.assert_not_called()

    def test_invalid_downloads_leave_no_files(self):
        with patch.object(nodes, "BIM_SIZE", 8):
            for body in (b"short", b"too large", b"testdata"):
                self.response.iter_content.return_value = [body]
                with self.assertRaises((RuntimeError, ValueError)):
                    nodes._bim_path(nodes.BIM_MODEL)
            self.response.headers = {"Content-Type": "text/html; charset=UTF-8"}
            with self.assertRaisesRegex(RuntimeError, "Google Drive"):
                nodes._bim_path(nodes.BIM_MODEL)
        self.assertEqual(list(self.root.iterdir()), [])


class BiMVFITest(unittest.TestCase):
    def test_reject_before_deserialization(self):
        with patch.object(torch, "load") as load:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                converter.read_weights(b"invalid checkpoint")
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
