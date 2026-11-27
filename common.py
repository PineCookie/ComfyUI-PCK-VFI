import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management


class PReLU(nn.PReLU):
    """PReLU whose weight follows the input's device and dtype, so it works with ComfyUI's partial loading."""
    def forward(self, x):
        return F.prelu(x, comfy.model_management.cast_to(self.weight, x.dtype, x.device))
