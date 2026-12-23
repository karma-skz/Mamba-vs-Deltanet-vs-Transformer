# Copied code

- `mamba_py.py`, `pscan.py`: from [alxndrTL/mamba.py](https://github.com/alxndrTL/mamba.py)
  at commit `5c4136c2c28bc10d5d6655aa81b7a60051b50f00`, MIT ([license](LICENSE.mamba_py)).
- `fla_delta.py`: DeltaNet layer and delta rule from
  [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
  at revision `1c41f70bc8cd1844f646d6477a4f5d8b704d4ff6`, MIT ([license](LICENSE.flash_linear_attention)).

I cut both down to the forward pass these models use (no incremental decoding,
gates or CUDA extensions). Parameter names are unchanged.
