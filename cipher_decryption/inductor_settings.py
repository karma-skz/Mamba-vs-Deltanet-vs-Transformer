import torch


def precision_preserving_options():
    return {"emulate_precision_casts": True, "eager_numerics.division_rounding": True}


def ensure_recompile_budget(minimum_recompiles=32):
    dynamo_config = torch._dynamo.config
    for setting_name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dynamo_config, setting_name):
            current_limit = getattr(dynamo_config, setting_name)
            setattr(dynamo_config, setting_name, max(current_limit, minimum_recompiles))
            return
