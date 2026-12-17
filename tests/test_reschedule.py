from dataclasses import replace
import unittest

from configs.config_settings import ProblemParameters
from src.data.dataset import Block, Mine
from src.data.instance import MineInstance
from src.data.precedences import Precedences
from src.evaluation.metrics import Extraction, Plan, checked_evaluation
from src.evaluation.reschedule import reschedule


class RescheduleTests(unittest.TestCase):
    def setUp(self):
        mine = Mine((Block(1, 1, 0, 0, 1, tonnes=1),
                     Block(2, 2, 0, 0, 2, tonnes=1),
                     Block(3, 3, 0, 0, -5, tonnes=2),
                     Block(4, 4, 0, 0, 20, tonnes=1)))
        parents = Precedences({1: set(), 2: {1}, 3: set(), 4: {3}})
        self.instance = MineInstance(mine, parents, ProblemParameters(periods=2, discount_rate=0.1, capacity=2))
        self.plan = Plan((Extraction(1), Extraction(2), Extraction(3, 1), Extraction(4, 1)))

    def test_swaps_dependent_groups_at_full_capacity(self):
        result, iterations = reschedule(self.instance, self.plan)
        self.assertEqual(iterations, 1)
        self.assertEqual(result, Plan((Extraction(3), Extraction(4), Extraction(1, 1), Extraction(2, 1))))
        self.assertAlmostEqual(checked_evaluation(self.instance, result).npv, 15 + 3 / 1.1)
        self.assertEqual(reschedule(self.instance, result), (result, 0))

    def test_tonnage_requires_moving_both_lighter_blocks(self):
        problem = replace(self.instance.problem, capacity=3, capacity_unit="tonnes")
        plan = Plan((Extraction(1), Extraction(2), Extraction(4, 1)))
        parents = Precedences({1: set(), 2: {1}, 3: set(), 4: set()})
        mine = Mine(tuple(replace(b, tonnes=3) if b.id == 4 else b for b in self.instance.mine.blocks))
        instance = MineInstance(mine, parents, problem)
        result, _ = reschedule(instance, plan)
        self.assertEqual(result, Plan((Extraction(4), Extraction(1, 1), Extraction(2, 1))))

    def test_can_postpone_a_cost_without_adding_unselected_blocks(self):
        plan = Plan((Extraction(3),))
        self.assertEqual(reschedule(self.instance, plan), (Plan((Extraction(3, 1),)), 1))

    def test_cost_cannot_be_postponed_past_its_dependent(self):
        plan = Plan((Extraction(3), Extraction(4)))
        self.assertEqual(reschedule(self.instance, plan), (plan, 0))

    def test_empty_and_undiscounted_plans_preserve_order(self):
        self.assertEqual(reschedule(self.instance, Plan()), (Plan(), 0))
        problem = replace(self.instance.problem, discount_rate=0)
        self.assertEqual(reschedule(replace(self.instance, problem=problem), self.plan), (self.plan, 0))

    def test_rejects_unsupported_horizon(self):
        with self.assertRaisesRegex(ValueError, "uno o dos"):
            reschedule(replace(self.instance, problem=ProblemParameters(periods=3)), self.plan)
