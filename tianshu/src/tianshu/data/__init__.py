"""数据生成与加载。"""
from tianshu.data.synthetic import (
    LatentRule,
    DEFAULT_RULES,
    generate_random_birth,
    generate_dataset,
    apply_rules,
)

__all__ = [
    "LatentRule",
    "DEFAULT_RULES",
    "generate_random_birth",
    "generate_dataset",
    "apply_rules",
]
