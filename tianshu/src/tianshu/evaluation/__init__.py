"""验证层：基底率、命中率、显著性检验。

核心方法论：对每条断言，构建 2x2 列联表 (断言 yes/no × 事件 yes/no)，
然后用 Fisher's exact test 计算 p 值、OR（odds ratio），从而判断该断言
在样本上是否显著优于"随机 + 基底率"。
"""
from tianshu.evaluation.base_rate import (
    ContingencyTable,
    assertion_vs_event,
    evaluate_assertion_set,
)

__all__ = [
    "ContingencyTable",
    "assertion_vs_event",
    "evaluate_assertion_set",
]
