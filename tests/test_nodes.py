"""Node scheduling tests use lightweight models and never download checkpoints."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent.parent), str(ROOT.parent)]
nodes = importlib.import_module(f"{ROOT.name}.nodes")
bench = importlib.import_module(f"{ROOT.name}.scripts.benchmark")


class NodeTest(unittest.TestCase):
    def setUp(self):
        self.patcher = Mock(load_device=torch.device("cpu"))
        self.patcher.model_dtype.return_value = torch.float32
        self.model = self.patcher.model
        self.model.memory_used_forward.return_value = 1024
        for name, value in [("load_models_gpu", None), ("get_total_memory", 2**30),
                            ("intermediate_device", "cpu"), ("intermediate_dtype", torch.float32)]:
            self.enter_patch(nodes.model_management, name, return_value=value)
        self.progress = self.enter_patch(nodes.comfy.utils, "ProgressBar")
        self.bar = self.enter_patch(nodes, "tqdm")
        self.images = torch.linspace(0, 1, 3)[:, None, None, None].expand(3, 33, 65, 3)

    def enter_patch(self, obj, name, **kwargs):
        context = patch.object(obj, name, **kwargs)
        self.addCleanup(context.stop)
        return context.start()

    def check_sequence(self, result):
        expected = torch.linspace(0, 1, 7)[:, None, None, None].expand(7, 33, 65, 3)
        torch.testing.assert_close(result, expected)
        self.progress.assert_called_once_with(4)
        self.assertEqual(self.progress.return_value.update.call_count, 4)
        self.assertEqual(self.model.encode_pair.call_count, 2)
        self.assertEqual(self.model.forward.call_count, 4)

    def test_gimm_reuses_features_and_crops(self):
        self.model.forward.side_effect = lambda a, b, pair, t, x, y: (torch.lerp(x, y, t) + 1) / 2
        result = nodes.GIMMVFIInterpolate.execute(self.patcher, self.images, 3, 0.5)[0]
        self.check_sequence(result)
        self.assertEqual(self.model.encode_frame.call_count, 3)
        self.model.memory_used_forward.assert_called_once_with((128, 128), (64, 96), torch.float32)

    def test_bim_auto_depth_and_compile(self):
        compile_fn = self.enter_patch(torch, "compile", side_effect=lambda fn, dynamic: fn)
        self.model.encode_pair.side_effect = lambda a, b, depth: (a, b)
        self.model.forward.side_effect = lambda pair, t: torch.lerp(*pair, t)
        result = nodes.BiMVFIInterpolate.execute(self.patcher, self.images, 3, torch_compile=True)[0]
        self.check_sequence(result)
        self.assertEqual(compile_fn.call_count, 2)
        self.model.memory_used_forward.assert_called_once_with((33, 65), torch.float32, 5)
        self.assertEqual(self.model.encode_pair.call_args.args[-1], 5)

    def test_bim_cache_is_local_to_each_run(self):
        compile_fn = self.enter_patch(torch, "compile", side_effect=lambda fn, dynamic: fn)
        self.model.encode_frame.side_effect = lambda frame, depth: frame.clone()
        self.model.forward.side_effect = lambda pair, t: torch.lerp(*pair, t)
        for images in (self.images, self.images.flip(0)):
            result = nodes.BiMVFIInterpolate.execute(self.patcher, images, 3, 4, True, True)[0]
            expected = torch.linspace(images[0, 0, 0, 0], images[-1, 0, 0, 0], 7)
            torch.testing.assert_close(result[:, 0, 0, 0], expected)
        self.model.encode_pair.assert_not_called()
        self.assertEqual(self.model.encode_frame.call_count, 6)
        self.assertEqual(self.model.forward.call_count, 8)
        compile_fn.assert_any_call(self.model.encode_frame, dynamic=False)
        calls = self.model.forward.call_args_list
        self.assertIs(calls[0].args[0][1], calls[2].args[0][0])
        self.assertIsNot(calls[2].args[0][1], calls[4].args[0][0])

    def test_short_inputs_pass_through(self):
        for count in (0, 1):
            images = self.images[:count]
            for cls in (nodes.GIMMVFIInterpolate, nodes.BiMVFIInterpolate):
                self.assertIs(cls.execute(None, images, 2, 1)[0], images)

    def test_rgba_error(self):
        for cls in (nodes.GIMMVFIInterpolate, nodes.BiMVFIInterpolate):
            with self.assertRaisesRegex(ValueError, "RGB"):
                cls.execute(self.patcher, torch.zeros(2, 32, 32, 4), 2, 1)

    def test_interrupt_closes_progress(self):
        self.model.forward.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            nodes.BiMVFIInterpolate.execute(self.patcher, self.images, 2)
        self.bar.return_value.__exit__.assert_called_once()

    def test_metrics_exclude_originals(self):
        reference = torch.zeros(5, 8, 8, 3)
        output = reference.clone()
        output[1::2] = 0.1
        psnr, ssim = bench.quality(output, reference, 2)
        self.assertAlmostEqual(psnr, 20, places=4)
        self.assertAlmostEqual(ssim, 0.0001 / 0.0101, places=5)
