"""Myopic search over pending cones with deterministic tie-breaking."""

from src.envs.mine_env import ADVANCE, STOP
from src.models.baseline import ConeStrategy, ConeStrategyParams
from src.models.register import register


@register("greedy", params=ConeStrategyParams)
class GreedyEstimator(ConeStrategy):
    deterministic = True
    policy_rollouts = 1

    def __init__(self, action_space="cone", random_state=0):
        self.action_space = action_space
        self.random_state = random_state

    def _choose(self, env, rng):
        actions = env.available_actions()
        best = STOP
        best_value = 0.0
        for action in actions:
            if isinstance(action, int):
                value = env.pending_value(env.state, action)
                if value > best_value:
                    best = action
                    best_value = value
        if best == STOP and ADVANCE in actions and env.state.used > 0:
            return ADVANCE
        return best
