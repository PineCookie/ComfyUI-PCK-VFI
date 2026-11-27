"""Convert the official BiM-VFI checkpoint (bim_vfi.pth) to a weights-only .safetensors file.

The .pth is a training checkpoint that also pickles the optimizer and learning rate scheduler, so
torch.load(weights_only=True) refuses it. It is read here with an unpickler that only rebuilds tensors and
replaces the scheduler objects with inert stubs, so nothing from the file is executed.

Usage: python convert_bim_vfi.py bim_vfi.pth [bim_vfi.safetensors]
"""

import collections
import hashlib
import pickle
import sys
import types

import torch
from safetensors.torch import save_file


class Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return Stub()

    def __setstate__(self, state):
        pass


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return torch._utils._rebuild_tensor_v2
        if module == "torch" and name.endswith("Storage"):
            return getattr(torch, name)
        if (module in ("__builtin__", "builtins") and name == "getattr") or module == "torch.optim.lr_scheduler":
            return Stub
        raise pickle.UnpicklingError(f"Refusing to load {module}.{name}")


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) == 3 else src.rsplit(".", 1)[0] + ".safetensors"
    restricted = types.ModuleType("restricted_pickle")
    restricted.Unpickler = Unpickler
    restricted.load = pickle.load
    checkpoint = torch.load(src, map_location="cpu", pickle_module=restricted, weights_only=False)
    sd = checkpoint["model"] if "model" in checkpoint else checkpoint
    sd = {k: v.contiguous() for k, v in sd.items()}
    if "bimfn.conv0.0.weight" not in sd:
        sys.exit("Not a BiM-VFI checkpoint.")
    save_file(sd, dst)
    with open(dst, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"Saved {len(sd)} tensors to {dst}\nsha256 {digest}")


if __name__ == "__main__":
    main()
