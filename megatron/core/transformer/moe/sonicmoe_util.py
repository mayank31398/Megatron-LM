# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

try:
    import sonicmoe
except ImportError:
    sonicmoe = None


def sonicmoe_is_available():
    """Check if grouped_gemm is available."""
    return sonicmoe is not None


def assert_sonicmoe_is_available():
    """Assert that sonicmoe is available."""
    assert sonicmoe_is_available(), (
        "sonicmoe is not available. Please run "
        "`pip install git+https://github.com/Dao-AILab/sonic-moe`."
    )


moe_TC_softmax_topk_layer = sonicmoe.moe_TC_softmax_topk_layer if sonicmoe_is_available() else None
