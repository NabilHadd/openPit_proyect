"""R3 uses the pending cone value only after a tie at the highest Q."""

import random
import unittest

from configs.config_settings import ProblemParameters
from src.data.dataset import Block, Mine
from src.data.instance import MineInstance
from src.data.precedences import Precedences
from src.envs.mine_env import ADVANCE, STOP
from src.models.dyna_q import DynaQEstimator
from src.models.prioritized_sweeping import PrioritizedSweepingEstimator
from src.models.q_learning import QLearningEstimator


class ConeTieBreakTests(unittest.TestCase):
    def setUp(self):
        # Target 2 is worth -2 with its predecessor, +18 once block 1 is gone.
        values = {1: -20, 2: 18, 3: 4, 4: 4, 5: -5}
        mine = Mine(tuple(Block(i, i, 0, 0, value) for i, value in values.items()))
        rules = Precedences({1: (), 2: (1,), 3: (), 4: (), 5: ()})
        self.instance = MineInstance(mine, rules, ProblemParameters(periods=2))
        self.model = self.fitted(QLearningEstimator)
        self.env = self.model.monitor_.env
        self.state = self.env.initial_state()

    def fitted(self, estimator, **params):
        model = estimator(action_space="cone", transitions=1, policy_rollouts=1, **params)
        model.fit(self.instance)
        model.q_.clear()
        return model

    def test_pending_predecessors_can_reverse_the_economic_order(self):
        after = self.env.view_step(self.state, 1).state
        for state, expected in ((self.state, 3), (after, 2)):
            choices = {self.model.select_action(state, (2, 3), epsilon=0) for _ in range(30)}
            self.assertEqual(choices, {expected})

    def test_highest_q_wins_even_when_another_cone_has_higher_value(self):
        self.model.q_[self.state, 5] = 1
        self.assertEqual(self.model.select_action(self.state, (2, 3, 5, STOP), epsilon=0), 5)

    def test_negative_values_still_rank_and_equal_values_remain_random(self):
        choices = {self.model.select_action(self.state, (2, 5), epsilon=0) for _ in range(30)}
        self.assertEqual(choices, {2})
        choices = {self.model.select_action(self.state, (1, 3, 4), epsilon=0) for _ in range(30)}
        self.assertEqual(choices, {3, 4})

    def test_stop_and_advance_keep_their_original_draw(self):
        tied = (2, 3, ADVANCE, STOP)
        for seed in range(30):
            original = random.Random(seed).choice(tied)
            expected = 3 if original in (2, 3) else original
            self.assertEqual(self.model._break_tie(self.state, tied, random.Random(seed)), expected)

    def test_exploration_and_legacy_mode_keep_uniform_draws(self):
        legacy = self.fitted(QLearningEstimator, cone_tie_break="random")
        for model, epsilon, candidates in ((self.model, 1, (2, 3, ADVANCE)),
                                           (legacy, 0, (2, 3, ADVANCE, STOP))):
            model.rng_ = random.Random(12)
            reference = random.Random(12)
            for _ in range(30):
                reference.random()  # epsilon decision
                expected = reference.choice(candidates)
                self.assertEqual(model.select_action(self.state, (2, 3, ADVANCE, STOP), epsilon), expected)

    def test_both_evaluations_rank_positive_ties_but_priority_still_stops_at_zero(self):
        for estimator in (QLearningEstimator, DynaQEstimator, PrioritizedSweepingEstimator):
            with self.subTest(estimator=estimator.__name__):
                model = self.fitted(estimator)
                env = model.monitor_.env
                stopped = model._policy_rollout(env, self.instance, set(), 0, stop_on_tie=True)
                self.assertEqual(stopped.stop_reason, "priority_tie")
                self.assertFalse(stopped.plan.extractions)
                model.q_[self.state, 2] = model.q_[self.state, 3] = 1
                for priority in (False, True):
                    for index in range(10):
                        result = model._policy_rollout(env, self.instance, set(), index, stop_on_tie=priority)
                        self.assertEqual(result.plan.extractions[0].block_id, 3)

    def test_invalid_mode_rejected_before_training(self):
        with self.assertRaisesRegex(ValueError, "cone_tie_break"):
            self.fitted(QLearningEstimator, cone_tie_break="unknown")
