"""Physical access and period opportunities are features, never action filters."""

import unittest

import numpy as np

from configs.config_settings import EnvironmentParameters, ProblemParameters
from src.data.dataset import Block, Mine
from src.data.instance import MineInstance
from src.data.precedences import Precedences
from src.envs.mine_env import ADVANCE, STOP, MineEnv
from src.models.dqn import ConeFeatures, DQNParams
from src.models.register import spec
from src.training.potential import SharedWastePotential


def scenario(action_space="cone", capacity=4):
    mine = Mine((
        Block(1, 0, 0, 2, -3, tonnes=2),
        Block(2, 1, 0, 2, -7, tonnes=2),
        Block(3, 0, 0, 1, 11, tonnes=2),
        Block(4, 1, 0, 1, 22, tonnes=1),
    ))
    rules = Precedences({1: (), 2: (), 3: (1,), 4: (1,)})
    problem = ProblemParameters(2, 0.1, capacity, "tonnes")
    env = MineEnv(mine, problem, rules, EnvironmentParameters(10, "external"), action_space)
    potential = SharedWastePotential(env.blocks, env.cones, problem.discount_rate)
    return env, ConeFeatures(env, potential, action_space, "economic")


def action_features(encoder, state, action):
    actions, rows = encoder(state)
    return rows[actions.index(action)]


class EconomicFeaturesTests(unittest.TestCase):
    def test_shared_waste_unlocks_two_ores_without_double_counting(self):
        env, encoder = scenario()
        state = env.initial_state()
        required = action_features(encoder, state, 1)
        other = action_features(encoder, state, 2)
        np.testing.assert_allclose(required[10:13] * encoder.scale, [3, 0, 33])
        np.testing.assert_allclose(other[10:13] * encoder.scale, [0, 7, 0])
        self.assertEqual(required[13], 0.5)
        self.assertEqual(required[15], 1)
        advance = action_features(encoder, state, ADVANCE)
        # One shared predecessor (2 t) and two ores (3 t) exceed the last 4 t by 1 t.
        self.assertEqual(advance[14], 0.25)

    def test_extracted_ore_is_neither_newly_open_nor_displaced(self):
        env, encoder = scenario()
        initial = env.initial_state()
        direct = action_features(encoder, initial, 3)
        self.assertAlmostEqual(direct[12] * encoder.scale, 22)
        self.assertEqual(direct[15], 0)
        state = env.cone_step(initial, 1).state
        ore = action_features(encoder, state, 3)
        self.assertEqual(ore[12], 0)
        self.assertAlmostEqual(ore[16] * encoder.scale, 22 - 22 / 1.1)

    def test_advancing_resets_capacity_and_prices_the_delay(self):
        env, encoder = scenario()
        state = env.cone_step(env.initial_state(), 1).state
        advance = action_features(encoder, state, ADVANCE)
        self.assertEqual(advance[13], 1)
        self.assertAlmostEqual(advance[15], 1 / 1.1)
        self.assertAlmostEqual(advance[16], 1 - 1 / 1.1)
        final = env.cone_step(state, ADVANCE).state
        after_waste = env.cone_step(final, 2).state
        ore = action_features(encoder, after_waste, 3)
        self.assertAlmostEqual(ore[16] * encoder.scale, 22 / 1.1)
        self.assertEqual(ore[14], 0.25)

    def test_both_views_preserve_actions_and_the_original_columns(self):
        for view in ("cursor", "cone"):
            env, encoder = scenario(view, capacity=None)
            base = ConeFeatures(env, SharedWastePotential(env.blocks, env.cones, 0.1), view)
            state = env.initial_state()
            for _ in range(5):
                actions, rows = encoder(state)
                old_actions, original = base(state)
                self.assertEqual(actions, old_actions)
                self.assertEqual(rows.shape, (len(actions), 17))
                np.testing.assert_array_equal(rows[:, :10], original)
                np.testing.assert_array_equal(rows[:, 13:15], 0)
                if not actions:
                    break
                state = env.view_step(state, actions[0]).state
            terminal = env.view_step(env.initial_state(), STOP).state
            self.assertEqual(encoder(terminal)[1].shape, (0, 17))

    def test_no_ore_and_no_remaining_capacity(self):
        mine = Mine((Block(1, 0, 0, 1, -4), Block(2, 1, 0, 1, -5)))
        instance = MineInstance(mine, Precedences({1: (), 2: ()}), ProblemParameters(capacity=1))
        for key in ("dqn", "double_dqn"):
            model = spec(key).estimator(transitions=10, feature_set="economic", policy_rollouts=1,
                                        batch_size=1, warmup=2, target_update=2).fit(instance)
            self.assertEqual(model.score(instance), 0)
            self.assertEqual(model.network_.n_features_in_, 17)
            self.assertEqual(model.n_updates_, 9)

    def test_unknown_feature_set_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "feature_set"):
            DQNParams(feature_set="invalid")
