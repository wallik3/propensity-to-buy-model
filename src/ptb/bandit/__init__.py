"""Bandits on the simulator: the contact channel per lead cell (the main one) and, as an
extra, the LP's optimal package against its runner-up per segment."""

from ptb.bandit.channel import (
    CELLS, CHANNEL_COST, CHANNEL_LIFT, CHANNELS, STATUS_QUO, THOMPSON_PRIOR, ChannelSimConfig, app_reach, best_channels,
    campaign_schedule, cell_of, channel_allocation, channel_beliefs, channel_choices, channel_learning_curve, channel_lifts, channel_monthly, channel_outcomes, channel_table,
    in_window, run_channels, run_channels_many, summarize_channels,
)
from ptb.bandit.env import (
    ARMS, PRICE_LEVELS, Episodes, arm_table, break_even_elasticity, build_episodes, expected_outcome, segment_arms,
    with_price_sensitivity,
)
from ptb.bandit.policies import Fixed, Oracle, Policy, TakeUpThompson, Uniform
from ptb.bandit.simulate import (
    BASELINE, SimConfig, best_arms, default_policies, final_choices, learning_curve, run, run_many, sensitivity,
    summarize,
)

__all__ = [
    "CELLS", "CHANNEL_COST", "CHANNEL_LIFT", "CHANNELS", "STATUS_QUO", "THOMPSON_PRIOR", "ChannelSimConfig", "app_reach", "best_channels",
    "campaign_schedule", "cell_of", "channel_allocation", "channel_beliefs", "channel_choices", "channel_learning_curve", "channel_lifts", "channel_monthly",
    "channel_outcomes", "channel_table", "in_window", "run_channels", "run_channels_many", "summarize_channels",
    "ARMS", "PRICE_LEVELS", "Episodes", "arm_table", "break_even_elasticity", "build_episodes", "expected_outcome",
    "segment_arms", "with_price_sensitivity",
    "Policy", "Fixed", "Uniform", "TakeUpThompson", "Oracle",
    "BASELINE", "SimConfig", "best_arms", "default_policies", "run", "run_many", "summarize", "final_choices",
    "learning_curve", "sensitivity",
]
