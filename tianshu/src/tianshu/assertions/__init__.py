"""命理断言形式化层：把古人的经验规则变成可查询的 Python 谓词。

用途：
- RQ1 基底率研究（对每条断言统计命中率）
- 少样本先验生成（把符合断言的命盘打上标签作为弱监督）
"""
from tianshu.assertions.dsl import (
    Assertion,
    ConditionFn,
    register,
    all_assertions,
    evaluate_all,
)
from tianshu.assertions import rules  # noqa: F401  触发规则注册

__all__ = [
    "Assertion",
    "ConditionFn",
    "register",
    "all_assertions",
    "evaluate_all",
]
