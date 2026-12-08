"""Step 4: test prices per segment with a multi-armed bandit."""

from ptb.bandit.env import ARM_NAMES, ARMS, LIST_ARM, Episodes, arm_table, build_episodes, expected_outcome
from ptb.bandit.policies import Fixed, Oracle, Policy, SharedCurveThompson, TakeUpThompson, Uniform
from ptb.bandit.simulate import (
    SimConfig, best_arms, default_policies, final_choices, learning_curve, run, run_many, sensitivity, summarize,
)

__all__ = [
    "ARMS", "ARM_NAMES", "LIST_ARM", "Episodes", "arm_table", "build_episodes", "expected_outcome",
    "Policy", "Fixed", "Uniform", "TakeUpThompson", "SharedCurveThompson", "Oracle",
    "SimConfig", "best_arms", "default_policies", "run", "run_many", "summarize", "final_choices",
    "learning_curve", "sensitivity",
]
