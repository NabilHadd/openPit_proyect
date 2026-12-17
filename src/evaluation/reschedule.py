"""Offline local search over dates only, independent of training and policy evaluation."""

from math import fsum, isclose

from src.data.instance import MineInstance
from src.evaluation.metrics import Extraction, Plan, block_usage, checked_evaluation, same_value


def _best_exchange(early, ancestors, descendants, values, loads, capacity):
    """Maximize the change in first-period value. The total raw value is fixed."""
    def group(ids):
        return ids, fsum(values[i] for i in ids), fsum(loads[i] for i in ids)

    def fits(load):
        return load <= capacity or isclose(load, capacity, rel_tol=1e-12)

    late = ancestors.keys() - early
    early_load = fsum(loads[i] for i in early)
    late_load = fsum(loads[i] for i in late)
    # Empty groups allow a one-way transfer in either direction.
    cuts = [group(set())] + [group(descendants[i] & early) for i in sorted(early)]
    additions = [group(set())] + [group(ancestors[i] - early) for i in sorted(late)]
    best_gain = 0.0
    best = early
    for cut, cost, freed in cuts:
        for addition, value, used in additions:
            gain = value - cost
            if gain <= best_gain:
                continue
            if not fits(early_load - freed + used) or not fits(late_load - used + freed):
                continue
            if any(ancestors[i] & cut for i in addition):
                continue
            best_gain = gain
            best = (early - cut) | addition
    return best


def reschedule(instance: MineInstance, plan: Plan) -> tuple[Plan, int]:
    """Return the best accepted schedule and the number of strict improvements."""
    problem = instance.problem
    if problem.periods > 2:
        raise ValueError("La optimización temporal admite uno o dos períodos")
    current = checked_evaluation(instance, plan)
    if problem.periods == 1 or not problem.discount_rate or not plan.extractions:
        return plan, 0

    blocks = instance.mine.by_id
    ancestors = {}
    descendants = {item.block_id: set() for item in plan.extractions}
    early = set()
    for item in plan.extractions:
        i = item.block_id
        if item.period == 0:
            early.add(i)
        ancestors[i] = {i}
        for parent in instance.precedences.predecessors[i]:
            ancestors[i].update(ancestors[parent])
        for parent in ancestors[i]:
            descendants[parent].add(i)

    values = {i: blocks[i].value for i in ancestors}
    if problem.capacity is None:
        capacity = float("inf")
        loads = dict.fromkeys(ancestors, 0.0)
    else:
        capacity = problem.capacity
        loads = {i: block_usage(blocks[i], problem) for i in ancestors}
    best = plan
    iterations = 0
    while True:
        proposed = _best_exchange(early, ancestors, descendants, values, loads, capacity)
        if proposed == early:
            return best, iterations
        # Stable partition preserves the original topological order within each period.
        first = [Extraction(item.block_id, 0) for item in plan.extractions if item.block_id in proposed]
        second = [Extraction(item.block_id, 1) for item in plan.extractions if item.block_id not in proposed]
        candidate = Plan(tuple(first + second))
        evaluation = checked_evaluation(instance, candidate)
        if evaluation.npv <= current.npv or same_value(evaluation.npv, current.npv):
            return best, iterations
        early = proposed
        best = candidate
        current = evaluation
        iterations += 1
