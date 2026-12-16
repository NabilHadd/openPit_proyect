"""Fixed-budget policy evaluations isolated from training transitions and random streams."""

from dataclasses import asdict
from pathlib import Path
from statistics import mean

from src.envs.mine_env import MineEnv
from src.evaluation.metrics import Plan, checked_evaluation
from src.training.rewards import discounted_value
from src.evaluation.plots import plot_history
from src.evaluation.reporter import write_json, write_plan_csv


class PolicyPrefix:
    """Compare only complete decisions, accumulating in the verifier's block order."""

    def __init__(self, env):
        self.env = env
        self.total = self.best = 0.0
        self.length = self.best_length = 0

    def observe(self, extractions):
        for extraction in extractions[self.length:]:
            block = self.env.blocks[extraction.block_id]
            self.total += discounted_value(block.value, extraction.period, self.env.parameters.discount_rate)
        self.length = len(extractions)
        if self.total > self.best:
            self.best = self.total
            self.best_length = self.length

    def result(self, instance, plan):
        prefix = Plan(plan.extractions[:self.best_length])
        return prefix, checked_evaluation(instance, prefix)


class PolicyMonitor:
    def __init__(self, instance, action_space, budget):
        self.env = MineEnv(instance.mine, instance.problem, instance.precedences,
                           instance.environment, action_space)
        self.points = {max(1, budget * i // 5) for i in range(1, 6)}
        self.history = []
        self.best = None
        self.weights = None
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
        policies = tuple(rollout(self.env, r) for r in range(model.policy_rollouts))
        values = [p.evaluation.npv for p in policies]
        record = {
            "transitions": transitions,
            "npv_mean": mean(values),
            "npv_min": min(values),
            "npv_max": max(values),
            "protected_npv_mean": mean(p.protected_evaluation.npv for p in policies),
            "negative_rollouts": sum(value < 0 for value in values),
            "samples": self.samples,
            "q_mean": self.q_sum / self.samples if self.samples else None,
            "td_mae": self.absolute_error / self.samples if self.samples else None,
        }
        network = getattr(model, "network_", None)
        if network is not None:
            record["loss"] = getattr(network, "loss_", None)
        self.history.append(record)
        self._reset_errors()
        if self.best is None or record["npv_mean"] > self.best["npv_mean"]:
            self.best = record
            self.weights = model.policy_weights()
        return policies

    def save(self, model, folder: Path):
        best_final = max(model.policy_, key=lambda rollout: rollout.evaluation.npv)
        write_plan_csv(folder / "best_observed.csv", model.best_observed_.plan)
        write_plan_csv(folder / "policy_best.csv", best_final.plan)
        protected = max(model.policy_, key=lambda r: r.protected_evaluation.npv)
        write_plan_csv(folder / "policy_protected_best.csv", protected.protected_plan)
        write_json(folder / "training.json", {
            "trace": model.trace_,
            "policy_evaluations": self.history,
            "episodes": [asdict(episode) for episode in model.history_],
            "policy_rollouts": [asdict(rollout) for rollout in model.policy_],
        })
        write_json(folder / "checkpoint.json", {
            "model": type(model).__name__,
            "params": model.get_params(),
            "evaluation": self.best,
            "weights": self.weights,
        })
        plot_history(model.history_, model.trace_, self.history, folder / "training.svg")
