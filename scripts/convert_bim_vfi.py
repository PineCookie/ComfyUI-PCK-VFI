"""Convert the official BiM-VFI checkpoint using PyTorch 2.6 or newer.

Usage: python convert_bim_vfi.py bim_vfi.pth [bim_vfi.safetensors]
"""

import hashlib
import io
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file


OFFICIAL_SHA256 = "510cbcb07a7f8fcb17b4da241bbee2a6e20a8eb9bb423cf4df4815b7cd6d1cc0"


class Stub:
    """Discard the scheduler and its bound method without resolving attributes."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def read_weights(data):
    # Load exactly the bytes we verified, whether supplied locally or downloaded.
    if hashlib.sha256(data).hexdigest() != OFFICIAL_SHA256:
        raise ValueError("SHA-256 mismatch. Only the official BiM-VFI training checkpoint is supported.")
    aliases = ["builtins.getattr", "__builtin__.getattr", "torch.optim.lr_scheduler.OneCycleLR"]
    with torch.serialization.safe_globals([(Stub, name) for name in aliases]):
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return {k: v.contiguous() for k, v in checkpoint["model"].items()}


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) == 3 else src.with_suffix(".safetensors")
    if dst.exists() and src.samefile(dst):
        sys.exit("Output must differ from the source checkpoint.")
    try:
        sd = read_weights(src.read_bytes())
    except ValueError as exc:
        sys.exit(str(exc))
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(dst))
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"Saved {len(sd)} tensors to {dst}\nsha256 {digest}")


if __name__ == "__main__":
    main()
