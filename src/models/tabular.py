"""Tabular value learning over the spatial mine environment: what Q-learning, Dyna-Q and
prioritized sweeping share. Not registered itself; each model is a registered subclass.

- action_space: how the agent moves through the mine (MineEnv, src/envs/mine_env.py).
  cursor (default): the 6-direction walk from the start block (Quelopana & Navarra); each
  move extracts the pending cone of the block it reaches. cone: free choice, as DQN: any
  pending cone that fits the capacity left, advance period or stop. In the cone view the
  cursor position plays no part in the dynamics, so the physical key drops it (two
  states with the same extracted blocks, period and capacity used share their Q values)
  and the position key is refused: it would forget everything that matters.

- fit runs epsilon-greedy episodes until `transitions` real steps have been taken. Epsilon
  is recomputed at every transition with the schedule of the model's YAML
  (src/models/exploration.py): it starts at `epsilon` and reaches 0 when the budget runs out.
- Each real transition goes to `observe`, the hook a subclass overrides. By default it is
  the Q-learning update; a planning model replaces it (e.g. update + simulated updates, or
  queue the pair by priority instead of updating it directly).
- An episode ends for real (no future value) on stop, all reachable blocks extracted or,
  in finite mode, the step limit. Reaching max_steps in external mode, or running out of
  budget, only interrupts it: the last update still counts the future value.
- Best observed: after every extraction the extracted set is a feasible plan; the one of
  highest VAN seen during training is the plan predict delivers.
- Policy: after training, the agent builds plans without exploration (always the action
  of highest Q). Training and both evaluations use the same extraction tie-break.
  Only the STOP-priority evaluation overrides a tied STOP before drawing an action.

Hyperparameters shared by every subclass are the fields of TabularParams; a subclass's
params dataclass inherits them and adds its own, and its __init__ lists all of them.
TabularQ itself is not a model: fit refuses to run without a registered subclass.

Planning subclasses (both require state: physical, since the position key is not Markov):
- Dyna-Q (src/models/dyna_q.py): LEARNED model, a dict (state_key, action) -> (state,
  reward, next_state, next_actions, terminal) of the transitions actually lived; planning
  never calls the simulator; its own RNG ("<seed>:planning"); planning_updates counter.
- Prioritized sweeping (src/models/prioritized_sweeping.py): heap of (-priority, counter,
  key, action), so ties never compare states; predecessors in dicts, never sets (set order
  of str changes between processes); with planning_steps > 0 observe queues the real pair
  by |td_error| instead of updating it directly.
- With planning_steps = 0 both are exactly Q-learning (tests/test_planning.py), and the
  PYTHONHASHSEED test (tests/test_golden_q_learning.py) covers them.
"""

from collections import Counter
from collections.abc import Hashable
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import random
from statistics import mean
from typing import ClassVar

from sklearn.utils.validation import check_is_fitted

from configs import integer
from src.data.dataset import Mine
from src.data.instance import MineInstance
from src.envs.mine_env import ACTION_SPACES, STOP, MineEnv, State
from src.evaluation.metrics import Evaluation, Plan, checked_evaluation, same_value
from src.evaluation.reporter import write_json
from src.models.base import MineEstimator
from src.models.exploration import SCHEDULES, epsilon_at
from src.training.monitor import PolicyMonitor
from src.training.potential import SharedWastePotential

INITIAL_Q = ("zero", "shared_waste")


@dataclass(frozen=True)
class TabularParams:
    """Hyperparameters of tabular value learning.

    state: what the Q table remembers of a state (physical: position + extracted blocks;
    position: only the position). transitions: training budget per seed (real steps).
    policy_rollouts: plans built with the learned policy after training.
    initial_q: value of a pair (state, action) never updated. zero: 0. shared_waste: the
    shared-waste potential of the state (src/training/potential.py), equivalent to
    potential-based reward shaping; STOP always starts at 0, its true value.
    action_space: cursor (6-direction walk from the start block) or cone (free choice of any
    cone, as DQN); cone requires state: physical.
    cone_tie_break: economic ranks tied extractions by pending value in cone mode.
    random keeps the original uniform draw. Neither changes epsilon exploration.
    """
    state: str = "physical"
    alpha: float = 1.0
    gamma: float = 1.0
    epsilon: float = 0.3                # initial epsilon of the schedule (fixed epsilon with "constant")
    epsilon_schedule: str = "constant"  # shape of the decrease, see src/models/exploration.py
    transitions: int = 100_000
    policy_rollouts: int = 20
    initial_q: str = "zero"
    action_space: str = "cursor"
    cone_tie_break: str = "economic"

    FIXED: ClassVar[tuple[str, ...]] = ("transitions", "policy_rollouts")  # budget and evaluation
    SMOKE: ClassVar[dict] = {"transitions": 500, "policy_rollouts": 2}

    def __post_init__(self):
        if self.state not in {"physical", "position"}:
            raise ValueError("state debe ser physical o position")
        if self.initial_q not in INITIAL_Q:
            raise ValueError(f"initial_q debe ser uno de {list(INITIAL_Q)}")
        if self.epsilon_schedule not in SCHEDULES:
            raise ValueError(f"epsilon_schedule debe ser uno de {sorted(SCHEDULES)}")
        if self.cone_tie_break not in ("economic", "random"):
            raise ValueError("cone_tie_break debe ser economic o random")
        if self.action_space not in ACTION_SPACES:
            raise ValueError(f"action_space debe ser uno de {list(ACTION_SPACES)}")
        if self.action_space == "cone" and self.state != "physical":
            raise ValueError("action_space: cone requiere state: physical (sin cursor, la clave position "
                             "no recordaría nada del estado)")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha debe estar en (0, 1]")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon <= 1:
            raise ValueError("gamma y epsilon deben estar en [0, 1]")
        integer(self.transitions, "transitions", 1)
        integer(self.policy_rollouts, "policy_rollouts", 1)


@dataclass(frozen=True)
class PositionKey:
    """Compact key: forgets what was extracted. steps_left keeps the task clock in finite mode
    (it is always 0 in external mode), so a step limit never contradicts the key."""
    position: int | None
    period: int
    steps_left: int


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
class PolicyRollout:
    rollout: int
    plan: Plan
    evaluation: Evaluation
    steps: int
    end: str
    tie_decisions: int
    all_zero_decisions: int
    unseen_state_decisions: int


@dataclass(frozen=True)
class TabularRollout(PolicyRollout):
    stop_reason: str | None


def policy_summary(rollouts: tuple[TabularRollout, ...]) -> dict:
    values = [r.evaluation.npv for r in rollouts]
    decisions = sum(r.steps for r in rollouts)
    empty = sum(not r.plan.extractions for r in rollouts)
    return {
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
        "stop_reasons": dict(Counter(r.stop_reason for r in rollouts if r.stop_reason)),
        "tie_decisions": sum(r.tie_decisions for r in rollouts) / decisions,
        "all_zero_decisions": sum(r.all_zero_decisions for r in rollouts) / decisions,
        "unseen_state_decisions": sum(r.unseen_state_decisions for r in rollouts) / decisions,
        "episode_cap_rollouts": sum(r.end == "episode_cap" for r in rollouts),
    }


class TabularQ(MineEstimator):
    """Subclasses define __init__ with every field of their params dataclass plus random_state."""
    name = "spatial-cone-tabular"
    cost_unit = "transitions"

    # --- contract -------------------------------------------------------------------------

    def fit(self, instance: MineInstance) -> "TabularQ":
        """Receives the instance only; a reference solution never reaches the model."""
        self._check_params()
        env = MineEnv(instance.mine, instance.problem, instance.precedences, instance.environment,
                      self.action_space)
        self._reset_learning()
        self._training_env = env
        if self.initial_q == "shared_waste":
            self._potential = SharedWastePotential(env.blocks, env.cones, instance.problem.discount_rate)
        self.monitor_ = PolicyMonitor(instance, self.action_space, self.transitions)
        best = self._start_trace(instance, self._counters(0, env))
        visited, pairs = set(), Counter()
        self.first_profitable_prefix_ = None
        self.first_profitable_episode_ = None

        def rollout(evaluation_env, index):
            return self._policy_rollout(evaluation_env, instance, visited, index)

        history = []
        transitions = 0
        while transitions < self.transitions:
            episode = len(history)
            state = env.reset()
            actions = env.available_actions()
            total = 0.0
            steps = 0
            while not state.terminal and steps < instance.environment.max_steps and transitions < self.transitions:
                epsilon = epsilon_at(self.epsilon_schedule, self.epsilon, transitions, self.transitions)
                action = self.select_action(state, actions, epsilon)
                key = self.state_key(state)
                visited.add(key)
                pairs[key, action] += 1
                following, reward, terminal = env.step(action)
                next_actions = env.available_actions()
                self.observe(state, action, reward, following, next_actions, terminal)
                transitions += 1
                steps += 1
                if len(following.extracted) != len(state.extracted):
                    total += reward
                    if self._offer(self._counters(transitions, env), total):
                        best = total, env.plan, episode, steps
                        if self.first_profitable_prefix_ is None:
                            self.first_profitable_prefix_ = {
                                "episode": episode, "step": steps, "transition": transitions,
                                "npv": checked_evaluation(instance, env.plan).npv,
                            }
                if transitions in self.monitor_.points:
                    self.policy_ = self.monitor_.evaluate(self, transitions, rollout)
                    self.stop_policy_ = tuple(
                        self._policy_rollout(self.monitor_.env, instance, visited, index, stop_on_tie=True)
                        for index in range(self.policy_rollouts)
                    )
                    record = self.monitor_.history[-1]
                    record["policy"] = policy_summary(self.policy_)
                    record["stop_policy"] = policy_summary(self.stop_policy_)
                state, actions = following, next_actions
            final = checked_evaluation(instance, env.plan)
            if not same_value(total, final.npv):
                raise RuntimeError("Las recompensas del episodio no coinciden con el VAN de su plan")
            end = env.termination_reason if state.terminal else (
                "budget" if transitions == self.transitions else "episode_cap")
            history.append(EpisodeRecord(episode, steps, final.npv, end))
            if state.terminal and final.npv > 0 and self.first_profitable_episode_ is None:
                self.first_profitable_episode_ = {
                    "episode": episode, "step": steps, "transition": transitions,
                    "npv": final.npv, "end": end,
                }

        violations = q_bound_violations(self, instance.mine)
        if violations:
            raise RuntimeError(f"Q supera el valor físicamente posible: {violations[:3]}")
        best_evaluation = checked_evaluation(instance, best[1])
        if not same_value(best_evaluation.npv, best[0]):
            raise RuntimeError("El mejor plan observado no coincide con su VAN verificado")
        self.instance_ = instance
        self.history_ = tuple(history)
        self.best_observed_ = ObservedPlan(best[1], best_evaluation, best[2], best[3])
        self.trace_ = tuple(self._trace)
        self.counters_ = self._counters(transitions, env)  # policy calls use a separate simulator
        self.n_transitions_ = transitions
        self.unique_states_ = len(visited)
        self.unique_pairs_ = len(pairs)
        self.pairs_visited_once_ = sum(count == 1 for count in pairs.values())
        self.pair_reuse_ = {
            "revisited_pairs": len(pairs) - self.pairs_visited_once_,
            "repeat_transitions": transitions - len(pairs),
            "repeat_rate": (transitions - len(pairs)) / transitions,
            "visits_per_pair": transitions / len(pairs),
            "max_visits": max(pairs.values()),
            "pairs_with_2_to_5_visits": sum(2 <= count <= 5 for count in pairs.values()),
            "pairs_with_6_plus_visits": sum(count >= 6 for count in pairs.values()),
        }
        return self

    def predict(self, instance: MineInstance) -> Plan:
        """The best plan observed while training. It belongs to the instance of fit, so
        any other instance is rejected."""
        check_is_fitted(self, "best_observed_")
        self._check_instance(instance)
        return self.best_observed_.plan

    def diagnostics(self) -> dict:
        check_is_fitted(self, "best_observed_")
        best = self.best_observed_
        return {
            "training": {"transitions": self.n_transitions_, "episodes": len(self.history_),
                         "first_profitable_prefix": self.first_profitable_prefix_,
                         "first_profitable_episode": self.first_profitable_episode_,
                         "pair_reuse": self.pair_reuse_,
                         "episode_ends": dict(sorted(Counter(e.end for e in self.history_).items())),
                         "unique_states": self.unique_states_, "unique_pairs": self.unique_pairs_,
                         "pairs_visited_once": self.pairs_visited_once_ / self.unique_pairs_},
            "best_checkpoint": self.monitor_.best,
            "best_observed": {"npv": best.evaluation.npv, "episode": best.episode, "step": best.step,
                              "blocks": len(best.plan.extractions)},
            "policy": policy_summary(self.policy_),
            "stop_policy": policy_summary(self.stop_policy_),
        }

    def save_artifacts(self, folder: Path) -> None:
        check_is_fitted(self, "best_observed_")
        self.monitor_.save(self, Path(folder), extra_history={
            "stop_policy_rollouts": [asdict(r) for r in self.stop_policy_],
            "training": self.diagnostics()["training"],
        })
        write_json(Path(folder) / "q-table.json", q_table_payload(self))

    def policy_weights(self):
        return q_table_payload(self)

    def compare_reference(self, reference_npv: float) -> dict[str, int]:
        """Policy rollouts whose VAN matches the reference; policy_always_matches is 1 when
        all of them do, so its total over seeds counts the seeds whose policy always matches."""
        check_is_fitted(self, "best_observed_")
        matches = sum(same_value(r.evaluation.npv, reference_npv) for r in self.policy_)
        return {"policy_matches": matches, "policy_rollouts": len(self.policy_),
                "policy_always_matches": int(matches == len(self.policy_))}

    # --- hooks for subclasses -------------------------------------------------------------

    def observe(self, state: State, action: str, reward: float, next_state: State,
                next_actions: tuple[str, ...], terminal: bool) -> None:
        """What fit does with each real transition. Default: one Q-learning update. A
        planning model overrides it (and may skip the direct update)."""
        self.update(state, action, reward, next_state, next_actions, terminal)

    def _extra_counters(self) -> dict[str, int]:
        """Counters of a subclass for counters_ and trace_ (e.g. planning_updates)."""
        return {}

    def _counters(self, transitions: int, env: MineEnv) -> dict[str, int]:
        """transitions: real steps (the budget, cost_unit); simulator_calls: calls of the
        environment's transition; updates: Q updates, real and simulated."""
        return {"transitions": transitions, "simulator_calls": env.calls, "updates": self.n_updates_,
                **self._extra_counters()}

    # --- tabular Q ------------------------------------------------------------------------

    def _reset_learning(self):
        """Empty Q table, update counter and training RNG; fit starts with them. Tests also
        use it to drive select_action and update without training."""
        self.rng_ = random.Random(self.random_state)
        self.q_: dict[tuple[Hashable, str], float] = {}
        self.n_updates_ = 0
        self._potential = None  # set by fit when initial_q is shared_waste

    def state_key(self, state: State) -> Hashable:
        if self.state == "position":
            return PositionKey(state.position, state.period, state.steps_left)
        if self.action_space == "cone":
            return replace(state, position=None)  # the last cone taken changes nothing ahead
        return state

    def value(self, state: State, action: str) -> float:
        """Q(state, action); a pair never updated has its initial value (initial_q)."""
        q = self.q_.get((self.state_key(state), action))
        if q is not None:
            return q
        if self._potential is None or action == STOP:
            return 0.0
        return self._potential(state)

    def best_actions(self, state: State, actions: tuple[int | str, ...]) -> tuple[int | str, ...]:
        """Every action tied at the maximum Q value."""
        if not actions:
            raise ValueError("No hay acciones disponibles")
        values = [self.value(state, a) for a in actions]
        best = max(values)
        return tuple(a for a, v in zip(actions, values) if v == best)

    def _break_tie(self, state: State, best: tuple[int | str, ...], rng: random.Random) -> int | str:
        """Keep the original chances of STOP and ADVANCE. Only rank tied extractions."""
        choice = rng.choice(best)
        if self.action_space != "cone" or self.cone_tie_break == "random":
            return choice
        if len(best) == 1 or not isinstance(choice, int):
            return choice

        env = self._training_env
        values = {
            action: sum(env.blocks[i].value for i in env.new_blocks(state, action))
            for action in best if isinstance(action, int)
        }
        highest = max(values.values())
        # Preserve the pilot's RNG stream when the first draw already won.
        if values[choice] == highest:
            return choice
        return rng.choice([action for action, value in values.items() if value == highest])

    def select_action(self, state: State, actions: tuple[int | str, ...], epsilon: float) -> int | str:
        """Training choice: epsilon-greedy, using the training RNG for ties.

        epsilon is recomputed by fit at every transition (decreasing schedule). A random
        exploration move never chooses STOP: stopping at random cut episodes short (~13
        steps) and deep blocks were rarely reached. STOP is still chosen when it is the
        action of highest Q."""
        if not actions:
            raise ValueError("No hay acciones disponibles")
        if self.rng_.random() < epsilon:
            moves = tuple(a for a in actions if a != STOP)
            return self.rng_.choice(moves or actions)
        return self._break_tie(state, self.best_actions(state, actions), self.rng_)

    def td_target(self, reward: float, next_state: State, next_actions: tuple[str, ...], terminal: bool) -> float:
        """reward + gamma * max Q(next): terminal=True only when the task really ends; an
        interruption still bootstraps."""
        if not terminal and not next_actions:
            raise ValueError("Transición no terminal sin acciones siguientes")
        bootstrap = 0.0 if terminal else max(self.value(next_state, a) for a in next_actions)
        return reward + self.gamma * bootstrap

    def td_error(self, state: State, action: str, reward: float, next_state: State,
                 next_actions: tuple[str, ...], terminal: bool) -> float:
        """How far Q(state, action) is from its target, without changing Q (e.g. a priority)."""
        return self.td_target(reward, next_state, next_actions, terminal) - self.value(state, action)

    def update(self, state: State, action: str, reward: float, next_state: State,
               next_actions: tuple[str, ...], terminal: bool) -> float:
        target = self.td_target(reward, next_state, next_actions, terminal)
        previous = self.value(state, action)
        if hasattr(self, "monitor_"):
            self.monitor_.observe(1, previous, abs(target - previous))
        updated = previous + self.alpha * (target - previous)
        self.q_[self.state_key(state), action] = updated
        self.n_updates_ += 1
        return updated

    def _policy_rollout(self, env: MineEnv, instance: MineInstance, visited: set, rollout: int,
                        *, stop_on_tie: bool = False) -> TabularRollout:
        rng = random.Random(f"{self.random_state}:policy:{rollout}")  # never touches the training RNG
        state = env.reset()
        steps = ties = zeros = unseen = 0
        stop_reason = None
        while not state.terminal and steps < instance.environment.max_steps:
            actions = env.available_actions()
            best = self.best_actions(state, actions)
            ties += len(best) > 1
            zeros += all(self.value(state, a) == 0 for a in actions)
            unseen += self.state_key(state) not in visited
            action = STOP if stop_on_tie and STOP in best else self._break_tie(state, best, rng)
            if action == STOP:
                if len(actions) == 1:
                    stop_reason = "forced"
                elif len(best) == 1:
                    stop_reason = "strict_best"
                else:
                    stop_reason = "priority_tie" if stop_on_tie else "random_tie"
            state, _, _ = env.step(action)
            steps += 1
        end = env.termination_reason if state.terminal else "episode_cap"
        return TabularRollout(rollout, env.plan, checked_evaluation(instance, env.plan), steps, end,
                              ties, zeros, unseen, stop_reason)


def q_bound_violations(model: TabularQ, mine: Mine) -> list[dict]:
    """No future return can exceed the positive value still in the ground (gamma <= 1).

    Only for the physical key. The position key forgets what was extracted, so it can
    credit the same block again and again: its Q is an approximation, not a true value."""
    if model.state != "physical":
        return []
    positive = {b.id: b.value for b in mine.blocks if b.value > 0}
    violations = []
    for (key, action), value in model.q_.items():
        extracted = getattr(key, "extracted", frozenset())
        bound = math.fsum(v for i, v in positive.items() if i not in extracted)
        if not math.isfinite(value) or value - bound > 1e-6:
            violations.append({"action": action, "q": value, "upper_bound": bound})
    return violations


def q_table_payload(model: TabularQ) -> dict:
    def key_payload(key):
        payload = asdict(key)
        if "extracted" in payload:
            payload["extracted"] = sorted(payload["extracted"])
        return payload
    return {"model": model.name, "entries": [
        {"state": key_payload(state), "action": action, "q": value}
        for (state, action), value in model.q_.items()
    ]}
