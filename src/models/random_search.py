"""Uniform search over legal cone actions, independent of hyperparameter tuning."""

from dataclasses import dataclass
from typing import ClassVar

from configs import integer
from src.models.baseline import ConeStrategy, ConeStrategyParams
from src.models.register import register


@dataclass(frozen=True)
class RandomSearchParams(ConeStrategyParams):
    transitions: int = 20_000
    policy_rollouts: int = 20
    FIXED: ClassVar[tuple[str, ...]] = ConeStrategyParams.FIXED + ("transitions", "policy_rollouts")
    SMOKE: ClassVar[dict] = {"transitions": 100, "policy_rollouts": 2}

    def __post_init__(self):
        super().__post_init__()
        integer(self.transitions, "transitions", 1)
        integer(self.policy_rollouts, "policy_rollouts", 1)


@register("random_search", params=RandomSearchParams)
class RandomSearchEstimator(ConeStrategy):
    def __init__(self, action_space="cone", transitions=20_000, policy_rollouts=20, random_state=0):
        self.action_space = action_space
        self.transitions = transitions
        self.policy_rollouts = policy_rollouts
        self.random_state = random_state

    def _choose(self, env, rng):
        return rng.choice(env.available_actions())
