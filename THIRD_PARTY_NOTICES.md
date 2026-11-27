# Third-party notices

This pack is distributed under the S-Lab License 1.0 (see `LICENSE`), the license of GIMM-VFI, which permits non-commercial use only. The model code is a reimplementation derived from the projects below.

## GIMM-VFI — https://github.com/GSeanCDAT/GIMM-VFI

- `gimm_vfi/model.py` reimplements the GIMM-VFI-R inference path.
- S-Lab License 1.0, Copyright 2024 S-Lab. The full text is in `LICENSE`.

## AMT — https://github.com/MCG-NKU/AMT

- The frame synthesis part of GIMM-VFI (decoders, update blocks, multi-flow combination) in `gimm_vfi/model.py` originates from AMT.
- Creative Commons Attribution-NonCommercial 4.0 International, Copyright (c) 2023 MCG-NKU. https://creativecommons.org/licenses/by-nc/4.0/

## RAFT — https://github.com/princeton-vl/RAFT

- `gimm_vfi/raft.py` is derived from RAFT (encoders, update block, correlation lookup, convex upsampling).

```
BSD 3-Clause License

Copyright (c) 2020, princeton-vl
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## softmax-splatting — https://github.com/sniklaus/softmax-splatting

- GIMM-VFI uses this project's CUDA kernel for forward warping. The `splat` function in `gimm_vfi/model.py` is an independent PyTorch implementation of the same summation splatting and shares no code with it.

## Model weights

No weights are included or downloaded. The checkpoint linked in the README is hosted by a third party and is subject to its own terms.
