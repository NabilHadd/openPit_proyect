"""Fixed-budget policy evaluations isolated from training transitions and random streams."""

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.envs.mine_env import STOP, MineEnv
from src.evaluation.metrics import Evaluation, Plan, period_breakdown, same_value
from src.evaluation.plots import plot_history
from src.evaluation.reporter import write_json, write_plan_csv


@dataclass(frozen=True)
class ObservedPlan:
    plan: Plan
    evaluation: Evaluation
    episode: int | None
    step: int        # step within its episode


@dataclass(frozen=True)
class EpisodeRecord:
    episode: int
    steps: int
    npv: float
    end: str  # stop | all_extracted | step_limit | episode_cap | budget


@dataclass(frozen=True)
class StrategyRollout:
    rollout: int
    plan: Plan
    evaluation: Evaluation
    steps: int
    end: str


@dataclass(frozen=True)
class PolicyRollout(StrategyRollout):
    tie_decisions: int
    all_zero_decisions: int
    unseen_state_decisions: int


@dataclass(frozen=True)
class TabularRollout(PolicyRollout):
    stop_reason: str | None


def policy_summary(rollouts: tuple[StrategyRollout, ...]) -> dict:
    values = [r.evaluation.npv for r in rollouts]
    decisions = sum(r.steps for r in rollouts)
    empty = sum(not r.plan.extractions for r in rollouts)
    result = {
        "rollouts": len(values),
        "npv_mean": mean(values),
        "npv_min": min(values),
        "npv_max": max(values),
        "profitable_rollouts": sum(value > 0 for value in values),
        "negative_rollouts": sum(value < 0 for value in values),
        "empty_rollouts": empty,
        "empty_rate": empty / len(values),
        "immediate_stops": sum(r.end == STOP and r.steps == 1 for r in rollouts),
        "ends": dict(Counter(r.end for r in rollouts)),
        "episode_cap_rollouts": sum(r.end == "episode_cap" for r in rollouts),
    }
    if isinstance(rollouts[0], PolicyRollout):
        result["tie_decisions"] = sum(r.tie_decisions for r in rollouts) / decisions
    if isinstance(rollouts[0], TabularRollout):
        result.update({
            "stop_reasons": dict(Counter(r.stop_reason for r in rollouts if r.stop_reason)),
            "all_zero_decisions": sum(r.all_zero_decisions for r in rollouts) / decisions,
            "unseen_state_decisions": sum(r.unseen_state_decisions for r in rollouts) / decisions,
        })
    return result


def compare_policy(rollouts: tuple[StrategyRollout, ...], reference_npv: float) -> dict[str, int]:
    matches = sum(same_value(r.evaluation.npv, reference_npv) for r in rollouts)
    return {"policy_matches": matches, "policy_rollouts": len(rollouts),
            "policy_always_matches": int(matches == len(rollouts))}


def best_final_plans(model):
    for name, rollouts in (("policy", model.policy_), ("stop_policy", model.stop_policy_)):
        best = max(rollouts, key=lambda rollout: rollout.evaluation.npv)
        yield name, best.plan


class PolicyMonitor:
    def __init__(self, instance, action_space, budget):
        self.env = MineEnv(instance.mine, instance.problem, instance.precedences,
                           instance.environment, action_space)
        self.points = {max(1, budget * i // 5) for i in range(1, 6)}
        self.history = []
        self.best = None
        self.weights = None
        self.best_stop = None
        self.stop_weights = None
        self._reset_errors()

    def _reset_errors(self):
        self.samples = 0
        self.q_sum = 0.0
        self.absolute_error = 0.0

    def observe(self, count, q_sum, absolute_error):
        self.samples += count
        self.q_sum += q_sum
        self.absolute_error += absolute_error

    def evaluate(self, model, transitions, rollout):
        policies = tuple(rollout(self.env, r, stop_on_tie=False) for r in range(model.policy_rollouts))
        started = perf_counter()
        stops = tuple(rollout(self.env, r, stop_on_tie=True) for r in range(model.policy_rollouts))
        # Each evaluation replaces the previous timing so it follows the final STOP KPI.
        self.stop_rollout_seconds = (perf_counter() - started) / len(stops)
        policy = policy_summary(policies)
        stop_policy = policy_summary(stops)
        record = {
            "transitions": transitions,
            "policy": policy,
            "stop_policy": stop_policy,
            **{key: policy[key] for key in ("npv_mean", "npv_min", "npv_max", "negative_rollouts")},
            "samples": self.samples,
            "q_mean": self.q_sum / self.samples if self.samples else None,
            "td_mae": self.absolute_error / self.samples if self.samples else None,
        }
        network = getattr(model, "network_", None)
        if network is not None:
            record["loss"] = getattr(network, "loss_", None)
        self.history.append(record)
        self._reset_errors()
        improved = self.best is None or policy["npv_mean"] > self.best["npv_mean"]
        stop_improved = self.best_stop is None or stop_policy["npv_mean"] > self.best_stop["npv_mean"]
        if improved or stop_improved:
            weights = model.policy_weights()
            if improved:
                self.best = record
                self.weights = weights
            if stop_improved:
                self.best_stop = {"transitions": transitions, **stop_policy}
                self.stop_weights = weights
        return policies, stops

    def diagnostics(self, model):
        final = self.history[-1]
        result = {
            "best_checkpoint": self.best,
            "best_stop_checkpoint": self.best_stop,
        }
        for name, plan in best_final_plans(model):
            result[name] = {**final[name], "best_periods": period_breakdown(model.instance_, plan)}
        result["stop_policy"]["seconds_per_rollout"] = self.stop_rollout_seconds
        return result

    def save(self, model, folder: Path, *, extra_history=None):
        write_plan_csv(folder / "best_observed.csv", model.best_observed_.plan)
        for name, plan in best_final_plans(model):
            write_plan_csv(folder / f"{name}_best.csv", plan)
        write_json(folder / "training.json", {
            **(extra_history or {}),
            "trace": model.trace_,
            "policy_evaluations": self.history,
            "episodes": [asdict(episode) for episode in model.history_],
            "stop_policy_rollouts": [asdict(r) for r in model.stop_policy_],
            "policy_rollouts": [asdict(rollout) for rollout in model.policy_],
        })
        for filename, stop_on_tie, evaluation, weights in (
            ("checkpoint.json", False, self.best, self.weights),
            ("checkpoint_stop.json", True, self.best_stop, self.stop_weights),
        ):
            write_json(folder / filename, {
                "model": type(model).__name__,
                "params": model.get_params(),
                "stop_on_tie": stop_on_tie,
                "evaluation": evaluation,
                "weights": weights,
            })
        plot_history(model.history_, model.trace_, self.history, folder / "training.svg")
