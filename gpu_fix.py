"""Fix for NVIDIA GTX 16xx GPUs (e.g. GTX 1650 Ti).

Focoos runs inference in fp16 on the GPU: on these cards it returns empty
results ("No detections!"). Importing this module BEFORE focoos forces full
precision (fp32), which works and is still fast.

Usage, as the first import of the script:
    import gpu_fix  # noqa: F401
    from focoos import ModelManager
"""
import torch

_OrigAutocast = torch.autocast


class _FP32Autocast(_OrigAutocast):
    def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        super().__init__(device_type, dtype=dtype, enabled=False)


torch.autocast = _FP32Autocast
