"""Fix per GTX 1650 Ti (serie GTX 16xx).

Focoos fa girare l'inferenza in fp16 sulla GPU: su questa scheda produce
risultati vuoti ("No detections!"). Importando questo file PRIMA di focoos
si forza la precisione piena (fp32), che funziona ed è comunque veloce.

Uso, come prima riga dello script:
    import gpu_fix  # noqa: F401
    from focoos import ModelManager
"""
import torch

_OrigAutocast = torch.autocast


class _FP32Autocast(_OrigAutocast):
    def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        super().__init__(device_type, dtype=dtype, enabled=False)


torch.autocast = _FP32Autocast
