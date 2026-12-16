"""action_space of the tabular models: cursor (the 6-direction walk from the start block,
the default) or cone (free choice of any cone, as DQN). DQN's own cursor mode is tested in
tests/test_dqn.py and the environment views in tests/test_env.py."""

import unittest

from configs import PROJECT_ROOT
from configs.config_settings import EnvironmentParameters, ProblemParameters, load_config
from golden_support import cases
from src.data.instance import MineInstance
from src.envs.mine_env import ADVANCE, START, STOP
from src.evaluation.tiny_oracle import enumerate_tiny, tiny_mine
from src.models.dyna_q import DynaQEstimator, DynaQParams
from src.models.prioritized_sweeping import PrioritizedSweepingEstimator, PrioritizedSweepingParams
from src.models.q_learning import QLearningEstimator, QLearningParams
from src.models.register import load_models
from test_planning import same_fit

TABULAR = (QLearningEstimator, DynaQEstimator, PrioritizedSweepingEstimator)


def tiny_instance(problem=ProblemParameters()) -> MineInstance:
    mine, rules = tiny_mine()
    return MineInstance(mine, rules, problem, EnvironmentParameters(20, "external"))


class TabularActionSpaceTests(unittest.TestCase):
    def test_cursor_is_the_default_and_cone_is_validated(self):
        for estimator in TABULAR:
            self.assertEqual(estimator().action_space, "cursor")
        for kind in (QLearningParams, DynaQParams, PrioritizedSweepingParams):
            with self.subTest(kind=kind.__name__), self.assertRaisesRegex(ValueError, "action_space"):
                kind(action_space="free")
            kind(action_space="cone")
        with self.assertRaisesRegex(ValueError, "physical"):
            QLearningParams(state="position", action_space="cone")

    def test_cone_view_reaches_the_closed_subset_optimum_of_the_tiny_mine(self):
        """Without a cursor every closed set can be built, so the target is the subset
        optimum, not the optimum of the walk from the start block."""
        mine, rules = tiny_mine()
        target = enumerate_tiny(mine, rules, EnvironmentParameters(12, "finite")).closed_subset_optimum
        for estimator in TABULAR:
            for seed in range(3):
                with self.subTest(model=estimator.__name__, seed=seed):
                    model = estimator(action_space="cone", transitions=3000, policy_rollouts=3,
                                      random_state=seed).fit(tiny_instance())
                    self.assertEqual(model.score(model.instance_), target)
                    self.assertTrue(all(r.evaluation.npv == target for r in model.policy_))

    def test_cone_view_chooses_cones_and_its_key_forgets_the_position(self):
        instance = tiny_instance(ProblemParameters(2, 0.1, 3))
        ids = {b.id for b in instance.mine.blocks}
        for estimator in TABULAR:
            with self.subTest(model=estimator.__name__):
                model = estimator(action_space="cone", transitions=500, policy_rollouts=2).fit(instance)
                actions = {action for _, action in model.q_}
                self.assertLessEqual(actions, ids | {ADVANCE, STOP})
                self.assertNotIn(START, actions)
                self.assertTrue(actions & ids)
                self.assertTrue(all(key.position is None for key, _ in model.q_))
                self.assertTrue(model.best_observed_.evaluation.feasible)
                self.assertTrue(all(r.evaluation.feasible for r in model.policy_))
                self.assertEqual(model.counters_["transitions"], 500)

    def test_zero_planning_steps_is_exactly_q_learning_in_the_cone_view_too(self):
        for name in ("tiny-physical-finite-one", "grid-physical-external-multi"):
            instance, params = cases()[name]
            params = {**params, "action_space": "cone"}
            baseline = QLearningEstimator(**params, random_state=1).fit(instance)
            for planner in (DynaQEstimator, PrioritizedSweepingEstimator):
                with self.subTest(case=name, model=planner.__name__):
                    model = planner(**params, planning_steps=0, random_state=1).fit(instance)
                    self.assertTrue(same_fit(model, baseline))

    def test_the_cone_experiment_runs_the_five_models_freely_with_the_same_budget_and_seeds(self):
        """configs/cone/: the comparison of the 5 models with the same actions, as main.py reads it."""
        config = load_config(PROJECT_ROOT / "configs" / "cone" / "config.yml")
        self.assertEqual(config.experiments, ("q_learning", "dyna_q", "prioritized_sweeping", "dqn", "double_dqn"))
        self.assertEqual(config.seeds, tuple(range(10)))
        self.assertEqual(config.model_file("dqn"), PROJECT_ROOT / "configs" / "cone" / "dqn.yml")
        settings = load_models(config, config.experiments)
        for key, values in settings.items():
            with self.subTest(model=key):
                params = values.params
                self.assertEqual((params.action_space, params.transitions, params.epsilon, params.epsilon_schedule,
                                  params.gamma), ("cone", 20_000, 0.3, "constant", 1.0))

    def test_the_two_views_learn_different_things_from_the_same_seed(self):
        instance = tiny_instance()
        cursor = QLearningEstimator(transitions=300, policy_rollouts=1).fit(instance)
        cone = QLearningEstimator(transitions=300, policy_rollouts=1, action_space="cone").fit(instance)
        self.assertIn(START, {action for _, action in cursor.q_})
        self.assertNotIn(START, {action for _, action in cone.q_})


if __name__ == "__main__":
    unittest.main()
