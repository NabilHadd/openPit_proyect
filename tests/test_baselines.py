"""Independent plan search and direct decisions under the same physical constraints."""

import unittest
from unittest.mock import patch

from configs.config_settings import ProblemParameters
from src.data.dataset import Block, Mine
from src.data.instance import MineInstance
from src.data.precedences import Precedences
from src.envs.mine_env import STOP
from src.evaluation.metrics import Extraction, Plan
from src.models.greedy import GreedyEstimator
from src.models.random_search import RandomSearchEstimator


def instance(values, parents=None, **problem):
    blocks = tuple(Block(i, i, 0, 0, value) for i, value in enumerate(values, start=1))
    rules = {block.id: (parents or {}).get(block.id, ()) for block in blocks}
    return MineInstance(Mine(blocks), Precedences(rules), ProblemParameters(**problem))


class BaselineTests(unittest.TestCase):
    def test_greedy_counts_shared_waste_only_once(self):
        mine = instance([-8, 10, 7], {2: (1,), 3: (1,)})
        model = GreedyEstimator().fit(mine)
        self.assertEqual(model.score(mine), 9)
        self.assertEqual(model.counters_["transitions"], 2)
        self.assertEqual(model.predict(mine), Plan((Extraction(1), Extraction(2), Extraction(3))))

    def test_greedy_rejects_a_negative_investment_even_if_jointly_profitable(self):
        mine = instance([-8, 6, 6], {2: (1,), 3: (1,)}, periods=2, capacity=3)
        model = GreedyEstimator().fit(mine)
        self.assertEqual(model.predict(mine), Plan())
        self.assertEqual(model.policy_[0].end, STOP)
        self.assertEqual(model.counters_["transitions"], 1)

    def test_greedy_advances_to_recover_capacity_and_discounts_future_income(self):
        mine = instance([11, 25], periods=2, discount_rate=0.1, capacity=1)
        model = GreedyEstimator().fit(mine)
        self.assertEqual(model.predict(mine), Plan((Extraction(2, 0), Extraction(1, 1))))
        self.assertAlmostEqual(model.score(mine), 35)
        self.assertEqual(model.counters_["transitions"], 3)

    def test_greedy_ties_are_seed_independent_and_zero_does_not_trigger_extraction(self):
        mine = instance([5, 5, 0])
        first = GreedyEstimator(random_state=7).fit(mine)
        second = GreedyEstimator(random_state=42).fit(mine)
        self.assertEqual(first.predict(mine), second.predict(mine))
        self.assertEqual(len(first.predict(mine).extractions), 2)

    def test_random_keeps_a_prefix_but_reports_the_complete_direct_loss(self):
        mine = instance([10, -15])
        with patch("random.Random.choice", side_effect=[1, 2, 1, 2]):
            model = RandomSearchEstimator(transitions=2, policy_rollouts=1).fit(mine)
        self.assertEqual(model.predict(mine), Plan((Extraction(1),)))
        self.assertEqual(model.trace_[-1][0]["transitions"], 1)
        self.assertEqual(model.diagnostics()["policy"]["npv_mean"], -5)
        self.assertEqual(model.counters_, {"transitions": 2, "simulator_calls": 2})

    def test_random_counts_stop_and_can_end_search_mid_episode(self):
        mine = instance([10, -15])
        with patch("random.Random.choice", side_effect=[STOP, 1, STOP]):
            model = RandomSearchEstimator(transitions=2, policy_rollouts=1).fit(mine)
        self.assertEqual(model.episodes_, 2)
        self.assertEqual(model.score(mine), 10)
        self.assertEqual(model.counters_["transitions"], 2)
        self.assertEqual(model.policy_[0].plan, Plan())

    def test_random_evaluation_does_not_change_the_search(self):
        mine = instance([-4, 9, -8], {2: (1,)})
        short = RandomSearchEstimator(transitions=45, policy_rollouts=1).fit(mine)
        long = RandomSearchEstimator(transitions=45, policy_rollouts=6).fit(mine)
        self.assertEqual(short.trace_, long.trace_)
        self.assertEqual(short.policy_[0], long.policy_[0])
        self.assertEqual(short.predict(mine), long.predict(mine))

    def test_invalid_budget_and_cursor_are_rejected(self):
        for model in (GreedyEstimator(action_space="cursor"), RandomSearchEstimator(action_space="cursor"),
                      RandomSearchEstimator(transitions=0), RandomSearchEstimator(policy_rollouts=0)):
            with self.subTest(model=model), self.assertRaises(ValueError):
                model.fit(instance([1]))
