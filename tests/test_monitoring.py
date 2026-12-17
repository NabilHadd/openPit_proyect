"""Training schedules, Double DQN and the independent schedule benchmark."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from configs.config_settings import ProblemParameters
from src.data.dataset import Block, Mine
from src.data.instance import MineInstance
from src.data.precedences import Precedences
from src.evaluation.metrics import period_breakdown
from src.evaluation.milp import solve_schedule
from src.models.double_dqn import DoubleDQNEstimator
from src.models.dqn import DQNEstimator
from src.models.register import load_settings
from src.models.q_learning import QLearningEstimator
from src.training.monitor import PolicyMonitor


def two_blocks():
    blocks = (Block(1, 0, 0, 1, 10), Block(2, 1, 0, 1, -30))
    return MineInstance(Mine(blocks), Precedences({1: (), 2: ()}))


class TrainingTests(unittest.TestCase):
    def test_stop_ticks_both_schedules_without_adding_a_replay_row(self):
        instance = two_blocks()
        for estimator in (DQNEstimator, DoubleDQNEstimator):
            model = estimator(transitions=2, warmup=1, epsilon=0, target_update=2,
                              batch_size=1, policy_rollouts=1)
            with self.subTest(model=estimator.__name__), patch.object(model, "_greedy", return_value=None):
                model.fit(instance)
                self.assertEqual(model.history_[0].end, "stop")
                self.assertEqual(model.n_updates_, 2)
                self.assertEqual(model.target_syncs_, [1, 2])
                self.assertEqual(model.counters_["simulator_calls"], 2)
                self.assertIsNot(model.network_, model._target)

    def test_forced_stop_still_ticks_schedules(self):
        instance = two_blocks()
        limited = MineInstance(instance.mine, instance.precedences, ProblemParameters(capacity=1))
        model = DQNEstimator(transitions=2, warmup=2, target_update=2, batch_size=1,
                             train_every=2, policy_rollouts=1).fit(limited)
        self.assertEqual(model.history_[0].end, "stop")
        self.assertEqual(model.target_syncs_, [2])
        self.assertEqual(model.n_updates_, 1)

    def test_double_selection_is_per_state_and_keeps_negative_evaluations(self):
        rows = np.zeros((5, 10))
        online = np.array([8, 1, -1, 0, 2])
        target = np.array([-4, 9, 8, 3, 7])
        lengths = [2, 2, 1]
        model = DoubleDQNEstimator()
        with patch.object(model, "q_values", side_effect=[online, target]):
            self.assertEqual(list(model._bootstrap(rows, object(), lengths)), [-4, 0, 7])
        classic = DQNEstimator()
        with patch.object(classic, "q_values", return_value=target):
            self.assertEqual(list(classic._bootstrap(rows, object(), lengths)), [9, 8, 7])

    def test_comparison_uses_matching_settings(self):
        folder = Path(__file__).resolve().parents[1] / "configs"
        for directory in (folder, folder / "cone"):
            with self.subTest(directory=directory):
                classic = load_settings("dqn", directory / "dqn.yml")
                double = load_settings("double_dqn", directory / "double_dqn.yml")
                self.assertEqual(classic.params, double.params)

    def test_monitoring_is_isolated_and_keeps_the_highest_mean(self):
        instance = two_blocks()
        params = dict(transitions=50, warmup=3, batch_size=2, target_update=10, policy_rollouts=2)
        current = DQNEstimator(**params).fit(instance)
        original = PolicyMonitor.__init__

        def final_only(monitor, instance, action_space, budget):
            original(monitor, instance, action_space, budget)
            monitor.points = {budget}

        with patch.object(PolicyMonitor, "__init__", final_only):
            control = DQNEstimator(**params).fit(instance)
        self.assertEqual(current.history_, control.history_)
        self.assertEqual(current.policy_, control.policy_)
        self.assertEqual(current.trace_, control.trace_)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            current.save_artifacts(folder)
            checkpoint = json.loads((folder / "checkpoint.json").read_text())
            history = json.loads((folder / "training.json").read_text())
            records = history["policy_evaluations"]
            self.assertEqual([r["transitions"] for r in records], [10, 20, 30, 40, 50])
            self.assertEqual(checkpoint["evaluation"], max(records, key=lambda r: r["npv_mean"]))
            self.assertTrue(checkpoint["weights"]["coefs"])
            self.assertEqual(sum(r["samples"] for r in records), current.n_updates_ * 2)
            self.assertIn("Mejor plan: 10", (folder / "training.svg").read_text())

    def test_checkpoint_weights_reproduce_predictions_at_the_selected_step(self):
        instance = two_blocks()
        predictions = {}
        original = PolicyMonitor.evaluate

        def evaluate(monitor, model, transitions, rollout):
            _, rows = model.features_(monitor.env.initial_state())
            predictions[transitions] = model.q_values(rows)
            return original(monitor, model, transitions, rollout)

        with patch.object(PolicyMonitor, "evaluate", evaluate):
            model = DoubleDQNEstimator(transitions=40, batch_size=2, warmup=4, policy_rollouts=2).fit(instance)
        with tempfile.TemporaryDirectory() as directory:
            model.save_artifacts(Path(directory))
            checkpoint = json.loads(Path(directory, "checkpoint.json").read_text())
        weights = checkpoint["weights"]
        _, output = model.features_(model.monitor_.env.initial_state())
        for i, (matrix, bias) in enumerate(zip(weights["coefs"], weights["intercepts"], strict=True)):
            output = output @ matrix + bias
            if i < len(weights["coefs"]) - 1:
                output = np.maximum(output, 0)
        step = checkpoint["evaluation"]["transitions"]
        np.testing.assert_allclose(output.ravel(), predictions[step])

    def test_stop_time_uses_only_the_final_batch_and_counts_empty_plans(self):
        model = DQNEstimator(transitions=2, policy_rollouts=4, warmup=10)
        with patch("src.training.monitor.perf_counter", side_effect=[1, 5, 10, 12]):
            model.fit(two_blocks())
        stop = model.diagnostics()["stop_policy"]
        self.assertEqual(stop["empty_rollouts"], 4)
        self.assertEqual(stop["seconds_per_rollout"], 0.5)
        self.assertNotIn("seconds_per_rollout", model.monitor_.history[-1]["stop_policy"])

    def test_stop_and_ordinary_select_independent_weights_before_the_final_step(self):
        model = DQNEstimator(transitions=3, policy_rollouts=1).fit(two_blocks())
        monitor = PolicyMonitor(model.instance_, model.action_space, 3)
        template = model.policy_[0]

        def rollout(env, index, *, stop_on_tie):
            value = stop if stop_on_tie else ordinary
            return replace(template, evaluation=replace(template.evaluation, npv=value))

        for step, (ordinary, stop) in enumerate([(10, 0), (-20, 10), (0, 10)], start=1):
            with patch.object(model, "policy_weights", return_value={"step": step}):
                model.policy_, model.stop_policy_ = monitor.evaluate(model, step, rollout)
        with tempfile.TemporaryDirectory() as directory:
            monitor.save(model, Path(directory))
            for filename, expected_step in (("checkpoint.json", 1), ("checkpoint_stop.json", 2)):
                checkpoint = json.loads(Path(directory, filename).read_text())
                self.assertEqual(checkpoint["stop_on_tie"], expected_step == 2)
                self.assertEqual(checkpoint["evaluation"]["transitions"], expected_step)
                self.assertEqual(checkpoint["evaluation"]["npv_mean"], 10)
                self.assertEqual(checkpoint["weights"]["step"], expected_step)

    def test_network_stop_priority_only_applies_when_no_positive_action_exists(self):
        for estimator in (DQNEstimator, DoubleDQNEstimator):
            model = estimator(transitions=1, policy_rollouts=1, action_space="cone").fit(two_blocks())
            for value in (-1, 0, 1):
                with self.subTest(model=estimator.__name__, value=value):
                    with patch.object(model, "q_values", side_effect=lambda rows: np.full(len(rows), value)):
                        result = model._policy_rollout(model.monitor_.env, model.instance_, 0, stop_on_tie=True)
                    self.assertEqual(bool(result.plan.extractions), value > 0)
                    if value > 0:
                        self.assertEqual(result.evaluation.npv, -20)

    def test_tabular_checkpoint_stays_at_first_equal_mean(self):
        instance = MineInstance(Mine((Block(1, 0, 0, 1, 10),)), Precedences({1: ()}))
        model = QLearningEstimator(action_space="cone", epsilon=1, transitions=10, policy_rollouts=1)
        model.fit(instance)
        self.assertEqual(model.monitor_.best["transitions"], 2)
        self.assertEqual(model.monitor_.weights["entries"][0]["q"], 10)
        self.assertEqual(model.monitor_.history[0]["td_mae"], 5)
        self.assertEqual(model.monitor_.history[-1]["td_mae"], 0)

    def test_curve_keeps_profit_inside_a_losing_episode(self):
        with patch("random.Random.randrange", return_value=0):
            model = DQNEstimator(transitions=2, policy_rollouts=1).fit(two_blocks())
        self.assertEqual(model.history_[0].npv, -20)
        with tempfile.TemporaryDirectory() as directory:
            model.save_artifacts(Path(directory))
            svg = Path(directory, "training.svg").read_text()
            self.assertIn("Mejor plan: 10", svg)
            self.assertIn("400.00,55.00", svg)

    def test_curve_includes_empty_plan_when_every_episode_loses(self):
        instance = MineInstance(Mine((Block(1, 0, 0, 1, -4),)), Precedences({1: ()}))
        model = DQNEstimator(transitions=3, policy_rollouts=1).fit(instance)
        with tempfile.TemporaryDirectory() as directory:
            model.save_artifacts(Path(directory))
            svg = Path(directory, "training.svg").read_text()
            self.assertIn("Mejor plan: 0", svg)
            self.assertIn("Mín: -4", svg)


class MilpTests(unittest.TestCase):
    def test_ore_requires_waste_in_previous_period_when_capacity_binds(self):
        mine = Mine((Block(1, 0, 0, 2, -4), Block(2, 0, 0, 1, 11)))
        rules = Precedences({1: (), 2: (1,)})
        instance = MineInstance(mine, rules, ProblemParameters(2, 0.1, 1))
        plan, result = solve_schedule(instance)
        self.assertAlmostEqual(result["npv"], 6)
        self.assertAlmostEqual(result["upper_bound"], 6)
        rows = period_breakdown(instance, plan)
        self.assertEqual([r["waste_blocks"] for r in rows], [1, 0])
        self.assertEqual([r["ore_blocks"] for r in rows], [0, 1])
        self.assertEqual([r["used"] for r in rows], [1, 1])
        self.assertAlmostEqual(sum(r["npv"] for r in rows), 6)

    def test_empty_plan_is_optimal_when_ore_is_inaccessible(self):
        mine = Mine((Block(1, 0, 0, 2, -4), Block(2, 0, 0, 1, 11)))
        instance = MineInstance(mine, Precedences({1: (), 2: (1,)}), ProblemParameters(capacity=1))
        plan, result = solve_schedule(instance)
        self.assertEqual(plan.extractions, ())
        self.assertEqual(result["npv"], 0)
