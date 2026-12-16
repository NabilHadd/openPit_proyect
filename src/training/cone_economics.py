"""One-step estimates from the mine alone, independent of learned Q and the reference."""

from src.envs.mine_env import ADVANCE, STOP


class ConeEconomics:
    def __init__(self, env, potential):
        self.env = env
        self.potential = potential
        self._estimates = {}

    def estimate(self, state, action):
        key = (state, action)
        if key not in self._estimates:
            step = self.env.preview_cone(state, action)
            future = 0.0 if step.terminal else self.potential(step.state)
            usage = step.state.used - state.used
            if usage <= 0:
                usage = len(step.extracted)
            # Planning can revisit old states. Bound the cache independently of the budget.
            if len(self._estimates) >= 32768:
                self._estimates.clear()
            self._estimates[key] = step.reward, future, usage
        return self._estimates[key]

    def initial_value(self, state, action, gamma):
        if action == STOP:
            return 0.0
        reward, future, _ = self.estimate(state, action)
        return reward + gamma * future

    def explore(self, state, moves, rng):
        """Half uniform, half best marginal value per unit of capacity."""
        targets = [a for a in moves if a != ADVANCE]
        if not targets or rng.random() < 0.5:
            return rng.choice(moves)
        current = self.potential(state)
        scores = {}
        for target in targets:
            reward, future, usage = self.estimate(state, target)
            scores[target] = (reward + future - current) / usage
        best = max(scores.values())
        return rng.choice([a for a in targets if scores[a] == best])
