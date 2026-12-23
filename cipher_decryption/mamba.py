from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cipher_decryption.triton_scan import linear_recurrence_scan, triton_scan_available
from cipher_decryption.vendor import mamba_py
from cipher_decryption.vendor.pscan import pscan as blelloch_scan


def scan_with_triton_on_cuda(decay, new_input):
    if decay.is_cuda and decay.dtype == torch.float32:
        return linear_recurrence_scan(decay, new_input)
    return blelloch_scan(decay, new_input)


class MambaBackbone(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.segment_size = settings.get("segment_size", 512)
        self.activation_checkpointing = settings.get("activation_checkpointing", True)
        self.config = mamba_py.MambaConfig(
            d_model=settings["d_model"],
            n_layers=settings["num_layers"],
            d_state=settings.get("d_state", 16),
            expand_factor=settings.get("expand", 2),
            d_conv=settings.get("d_conv", 4),
            dt_rank=settings.get("dt_rank", "auto"),
            dt_min=settings.get("dt_min", 0.001),
            dt_max=settings.get("dt_max", 0.1),
            dt_scale=settings.get("dt_scale", 1.0),
        )
        self.config.dt_init_floor = settings.get("dt_floor", 0.0001)
        self.layers = nn.ModuleList(
            [mamba_py.ResidualBlock(self.config) for _ in range(self.config.n_layers)]
        )
        self.use_triton_scan = bool(settings.get("triton_scan", False))
        if (
            self.use_triton_scan
            and torch.cuda.is_available()
            and not triton_scan_available()
        ):
            raise RuntimeError("triton_scan is enabled but Triton is not importable")

    def _empty_cache(self, hidden_states):
        caches = []
        for _ in self.layers:
            shape = (hidden_states.size(0), self.config.d_inner)
            options = {"device": hidden_states.device, "dtype": torch.float32}
            caches.append(
                (
                    torch.zeros(*shape, self.config.d_state, **options),
                    torch.zeros(*shape, self.config.d_conv - 1, **options),
                )
            )
        return caches

    def _chunk_with_triton_scan(self, layer, hidden_states, cache):
        # swap the scan inside the copied code for the Triton kernel
        mamba_py.pscan = scan_with_triton_on_cuda
        try:
            return layer.chunk_step(hidden_states, cache)
        finally:
            mamba_py.pscan = blelloch_scan

    def _chunk(self, hidden_states, caches):
        next_caches = []
        for layer, cache in zip(self.layers, caches):
            function = layer.chunk_step
            if self.use_triton_scan:
                function = partial(self._chunk_with_triton_scan, layer)
            if (
                self.training
                and self.activation_checkpointing
                and torch.is_grad_enabled()
            ):
                hidden_states, cache = checkpoint(
                    function, hidden_states, cache, use_reentrant=False
                )
            else:
                hidden_states, cache = function(hidden_states, cache)
            next_caches.append(tuple(state.clone() for state in cache))
        return hidden_states, next_caches

    def forward(self, hidden_states):
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            hidden_states = hidden_states.float()
            caches = self._empty_cache(hidden_states)
            outputs = []
            # scan in segments, carrying the state, to limit memory
            for start in range(0, hidden_states.size(1), self.segment_size):
                segment = hidden_states[:, start : start + self.segment_size]
                output, caches = self._chunk(segment, caches)
                outputs.append(output)
            return torch.cat(outputs, dim=1)
