"""Non-learning cone strategies using the same plan, trace and evaluation contracts as RL."""

from abc import abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from time import perf_counter
from typing import ClassVar

from sklearn.utils.validation import check_is_fitted

from src.data.instance import MineInstance
from src.envs.mine_env import MineEnv
from src.evaluation.metrics import Plan, checked_evaluation, period_breakdown, same_value
from src.evaluation.reporter import write_json, write_plan_csv
from src.models.base import MineEstimator
from src.training.monitor import StrategyRollout, compare_policy, policy_summary


@dataclass(frozen=True)
class ConeStrategyParams:
    action_space: str = "cone"
    FIXED: ClassVar[tuple[str, ...]] = ("action_space",)

    def __post_init__(self):
        if self.action_space != "cone":
            raise ValueError("Esta estrategia requiere action_space=cone")


class ConeStrategy(MineEstimator):
    """Search keeps improving prefixes. Independent executions retain even negative returns."""

    @abstractmethod
    def _choose(self, env: MineEnv, rng: random.Random) -> int | str:
        """Choose one legal action without seeing the reference plan."""

    def _episode(self, env, rng, index, *, search=False):
        env.reset()
        steps = 0
        total = 0.0
        end = "episode_cap"
        while steps < self.instance_.environment.max_steps:
            _, reward, terminal = env.step(self._choose(env, rng))
            steps += 1
            total += reward
            if search and self._offer(self._counters(env), total):
                self.best_plan_ = env.plan
            if terminal:
                end = env.termination_reason
                break
            if search and not self.deterministic and env.calls == self.transitions:
                end = "budget"
                break
        evaluation = checked_evaluation(self.instance_, env.plan)
        if not same_value(total, evaluation.npv):
            raise RuntimeError("Las recompensas del recorrido no coinciden con el VAN del plan")
        return StrategyRollout(index, env.plan, evaluation, steps, end)

    @staticmethod
    def _counters(env):
        return {"transitions": env.calls, "simulator_calls": env.calls}

    def fit(self, instance: MineInstance):
        self._check_params()
        self.instance_ = instance
        env = MineEnv(instance.mine, instance.problem, instance.precedences, instance.environment, self.action_space)
        _, self.best_plan_, _, _ = self._start_trace(instance, self._counters(env))
        rng = random.Random(self.random_state)
        self.episodes_ = 0
        budget = instance.environment.max_steps if self.deterministic else self.transitions
        while env.calls < budget:
            self._episode(env, rng, self.episodes_, search=True)
            self.episodes_ += 1
            if self.deterministic:
                break
        self.counters_ = self._counters(env)
        self.trace_ = tuple(self._trace)
        self.best_evaluation_ = checked_evaluation(instance, self.best_plan_)
        if not same_value(self.best_evaluation_.npv, self.trace_[-1][1]):
            raise RuntimeError("El VAN entregado no coincide con el mejor prefijo")

        # No learned weights or checkpoints. Evaluate the fixed rule only once at the end.
        started = perf_counter()
        self.policy_ = tuple(
            self._episode(env, random.Random(f"{self.random_state}:policy:{index}"), index)
            for index in range(self.policy_rollouts)
        )
        self.seconds_per_rollout_ = (perf_counter() - started) / len(self.policy_)
        return self

    def predict(self, instance: MineInstance) -> Plan:
        self._check_instance(instance)
        return self.best_plan_

    def diagnostics(self):
        check_is_fitted(self, "best_evaluation_")
        policy = policy_summary(self.policy_)
        policy["seconds_per_rollout"] = self.seconds_per_rollout_
        best = max(self.policy_, key=lambda r: r.evaluation.npv)
        policy["best_periods"] = period_breakdown(self.instance_, best.plan)
        return {
            "search": {**self.counters_, "episodes": self.episodes_},
            "best_observed": {"npv": self.best_evaluation_.npv, "blocks": len(self.best_plan_.extractions)},
            "policy": policy,
        }

    def compare_reference(self, reference_npv):
        check_is_fitted(self, "policy_")
        return compare_policy(self.policy_, reference_npv)

    def save_artifacts(self, folder: Path):
        check_is_fitted(self, "policy_")
        write_plan_csv(folder / "best_observed.csv", self.best_plan_)
        best = max(self.policy_, key=lambda r: r.evaluation.npv)
        write_plan_csv(folder / "policy_best.csv", best.plan)
        write_json(folder / "training.json", {
            "trace": self.trace_,
            "search": self.diagnostics()["search"],
            "policy_rollouts": [asdict(r) for r in self.policy_],
        })
