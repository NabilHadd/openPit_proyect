"""Exact scheduling benchmark, independent of training and the supplied plan."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from src.data.instance import MineInstance
from src.data.precedences import order_selection
from src.evaluation.metrics import Extraction, Plan, block_usage, checked_evaluation, same_value
from src.training.rewards import discounted_value


def solve_schedule(instance: MineInstance) -> tuple[Plan, dict]:
    """x[t,b] indicates extraction in period t. Within-period precedences allow a topological order."""
    problem = instance.problem
    blocks = instance.mine.by_id
    order = order_selection(blocks, instance.precedences)
    periods = range(problem.periods)
    n = len(order)
    positions = {block: i for i, block in enumerate(order)}
    edges = [(positions[parent], positions[child]) for child in order
             for parent in instance.precedences.predecessors[child]]
    rows = n + problem.periods * (len(edges) + int(problem.capacity is not None))
    matrix = lil_matrix((rows, n * problem.periods))
    upper = np.zeros(rows)
    for i, block in enumerate(order):
        matrix[i, i::n] = 1
        upper[i] = int(blocks[block].reachable)
    row = n
    for t in periods:
        end = (t + 1) * n
        for parent, child in edges:
            matrix[row, child:end:n] = 1
            matrix[row, parent:end:n] = -1
            row += 1
        if problem.capacity is not None:
            matrix[row, t * n:end] = [block_usage(blocks[b], problem) for b in order]
            upper[row] = problem.capacity
            row += 1

    costs = [-discounted_value(blocks[b].value, t, problem.discount_rate) for t in periods for b in order]
    result = milp(costs, integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix.tocsc(), -np.inf, upper),
                  options={"mip_rel_gap": 0.0})
    if not result.success:
        raise RuntimeError(f"MILP sin óptimo certificado: {result.message}")
    plan = Plan(tuple(Extraction(b, t) for t in periods for i, b in enumerate(order)
                      if result.x[t * n + i] > 0.5))
    evaluation = checked_evaluation(instance, plan)
    bound = -float(result.mip_dual_bound)
    if not same_value(evaluation.npv, -result.fun) or not same_value(evaluation.npv, bound):
        raise RuntimeError("El VAN verificado no coincide con el objetivo y la cota del MILP")
    return plan, {"npv": evaluation.npv, "upper_bound": bound, "gap": float(result.mip_gap),
                  "period_usage": evaluation.period_usage, "status": result.message}
