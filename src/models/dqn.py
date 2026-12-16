"""DQN (Mnih et al., 2015) over the cone view of the mine environment, with a small network
that generalizes BETWEEN BLOCKS.

Actions depend on `action_space` (MineEnv, src/envs/mine_env.py):
- cone (default): those of MineEnv.cone_actions: extract the pending cone of any block
  (every plan is feasible), advance the period, or stop. No cursor and no forced start.
- cursor: those of MineEnv.actions, as the tabular models: start at the start block, then
  move in 6 directions (each move extracts the pending cone of the block it reaches,
  possibly an empty one), advance the period, or stop. The features of a move are those of
  the cone of the block it reaches; its transitions are comparable with the tabular ones.

Q(s, a) is not a table: a small multilayer perceptron (scikit-learn's MLPRegressor, trained
online with partial_fit) receives a FEATURE VECTOR of the pair (state, action) and returns
its value. The features describe the action's cone in that state (src/models/dqn.py,
ConeFeatures), so what is learned about one block applies to every block that looks alike,
and the network has the same size for 100 or 3000 blocks:

    0 reward of the action: VAN of the pending cone, discounted at the current period
    1 change of the shared-waste potential (src/training/potential.py) that the action causes
    2 value of the ore in the pending cone
    3 pending blocks of the cone, over the reachable blocks
    4 depth of the block (0 = surface, 1 = deepest level)
    5 capacity of the period used after the action (0 without capacity)
    6 period of the state after the action, over the number of periods
    7 fraction of the reachable blocks already extracted
    8 shared-waste potential of the state
    9 1 for advance_period, 0 for an extraction
With feature_set=economic, columns 10-16 add required and unrelated waste costs,
newly accessible ore value, free capacity, excess demand for remaining ore and its
predecessors, individually accessible ore value within capacity, and delay cost.
Values (0, 1, 2, 8) are divided by the positive value of the reachable blocks, and so are
the rewards the network learns from, so its targets are of order 1.

STOP is never learned: its value is exactly 0 (the episode ends and nothing else is
earned), so the greedy choice compares the best Q of the other actions with 0, and the
target of a transition is reward + gamma * max(0, max Q(next)). A random exploration move
never chooses STOP, as in the tabular models.

Training (the usual DQN): epsilon-greedy episodes with the schedule of the YAML; every
non-STOP transition goes to a replay buffer (replay_size, the oldest is dropped) together with the
features of the actions of its next state, so a target needs no recomputation; after
`warmup` transitions of pure random exploration, every `train_every` transitions one
minibatch of batch_size transitions updates the network towards targets computed with a
TARGET network, a copy of the network refreshed every target_update transitions.

Budget and cost: transitions = actions taken (cost_unit). In the cone view one transition
extracts a whole chosen cone, in the cursor view it is one move, so transitions are
comparable only between models with the same action_space. Delivered plan: the best plan
observed while training, as in the tabular models; policy rollouts are diagnostics.
"""

from collections import Counter, deque
import copy
from dataclasses import dataclass
import math
from pathlib import Path
import random
from statistics import mean
from typing import ClassVar
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.utils.validation import check_is_fitted

from configs import integer
from src.data.instance import MineInstance
from src.envs.mine_env import ACTION_SPACES, ADVANCE, STOP, MineEnv, State
from src.evaluation.metrics import Extraction, Plan, block_usage, checked_evaluation, same_value
from src.models.base import MineEstimator
from src.models.exploration import SCHEDULES, epsilon_at
from src.models.register import register
from src.models.tabular import EpisodeRecord, ObservedPlan, PolicyRollout
from src.training.cone_economics import ConeEconomics
from src.training.monitor import PolicyMonitor, PolicyPrefix
from src.training.potential import SharedWastePotential

BASE_FEATURES = 10
ECONOMIC_FEATURES = 7


@dataclass(frozen=True)
class DQNParams:
    """gamma, epsilon, epsilon_schedule, transitions, policy_rollouts: as in the tabular
    models (transitions counts cone actions). Network: hidden_layers layers of hidden_units
    ReLU units, Adam with learning_rate. Replay: replay_size transitions, minibatches of
    batch_size every train_every transitions after warmup random ones; the target network is
    refreshed every target_update transitions. action_space: cone (any cone) or cursor
    (6-direction walk from the start block, as the tabular models)."""
    gamma: float = 1.0
    epsilon: float = 0.3
    epsilon_schedule: str = "constant"
    transitions: int = 20_000
    policy_rollouts: int = 20
    hidden_units: int = 32
    hidden_layers: int = 2
    learning_rate: float = 0.001
    batch_size: int = 32
    replay_size: int = 10_000
    warmup: int = 1_000
    train_every: int = 1
    target_update: int = 500
    action_space: str = "cone"
    feature_set: str = "base"

    stop_on_tie: bool = False
    exploration: str = "uniform"

    FIXED: ClassVar[tuple[str, ...]] = ("transitions", "policy_rollouts", "stop_on_tie")
    SMOKE: ClassVar[dict] = {"transitions": 300, "policy_rollouts": 2, "warmup": 50, "replay_size": 300,
                             "target_update": 100}

    def __post_init__(self):
        if self.feature_set not in ("base", "economic"):
            raise ValueError("feature_set debe ser base o economic")
        if type(self.stop_on_tie) is not bool:
            raise ValueError("stop_on_tie debe ser booleano")
        if self.exploration not in ("uniform", "economic"):
            raise ValueError("exploration debe ser uniform o economic")
        if self.exploration == "economic" and self.action_space == "cursor":
            raise ValueError("exploration: economic requiere cone o mineral")
        if self.epsilon_schedule not in SCHEDULES:
            raise ValueError(f"epsilon_schedule debe ser uno de {sorted(SCHEDULES)}")
        if self.action_space not in ACTION_SPACES:
            raise ValueError(f"action_space debe ser uno de {list(ACTION_SPACES)}")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon <= 1:
            raise ValueError("gamma y epsilon deben estar en [0, 1]")
        if not 0 < self.learning_rate < 1:
            raise ValueError("learning_rate debe estar en (0, 1)")
        for name in ("transitions", "policy_rollouts", "hidden_units", "hidden_layers", "batch_size",
                     "replay_size", "train_every", "target_update"):
            integer(getattr(self, name), name, 1)
        integer(self.warmup, "warmup", 0)
        if self.batch_size > self.replay_size:
            raise ValueError("batch_size no puede superar replay_size")


class ConeFeatures:
    """Actions of a state without STOP (as MineEnv.cone_actions with action_space cone, as
    MineEnv.actions with cursor) and their feature rows, computed with matrix products over
    the cone membership matrix. A cursor move is described by the cone of the block it
    reaches (empty if that block was already extracted)."""

    def __init__(self, env: MineEnv, potential: SharedWastePotential, action_space: str = "cone",
                 feature_set: str = "base"):
        if action_space not in ACTION_SPACES:
            raise ValueError(f"action_space debe ser uno de {list(ACTION_SPACES)}")
        self.env, self.parameters, self.action_space = env, env.parameters, action_space
        ids = sorted(env.blocks)
        self.index = {block_id: n for n, block_id in enumerate(ids)}
        self.candidates = [b for b in env.order if env.blocks[b].reachable]  # order of cone_actions
        self.target_is_ore = np.array([env.blocks[b].value > 0 for b in self.candidates])
        self.row_of = {block_id: row for row, block_id in enumerate(self.candidates)}
        members = np.zeros((len(self.candidates), len(ids)))
        for row, block_id in enumerate(self.candidates):
            members[row, [self.index[i] for i in env.cones[block_id]]] = 1.0
        self.members = members
        self.value = np.array([env.blocks[i].value for i in ids], dtype=float)
        self.ore_value = np.where(self.value > 0, self.value, 0.0) * np.array(
            [env.blocks[i].reachable for i in ids], dtype=float)
        self.usage = np.array([block_usage(env.blocks[i], self.parameters) for i in ids], dtype=float)
        zs = [env.blocks[b].z for b in self.candidates]
        top, bottom = max(zs), min(zs)
        self.depth = np.array([(top - z) / (top - bottom) if top > bottom else 0.0 for z in zs])
        self.scale = float(self.ore_value.sum()) or 1.0
        self.reachable = float(env.reachable_count)
        # shared-waste potential as matrices: ore rows, their value and the cost each waste block adds
        self.ore_rows = np.array([self.index[o] for o, _, _ in potential.terms], dtype=int)
        self.ore_values = np.array([v for _, v, _ in potential.terms], dtype=float)
        costs = np.zeros((len(potential.terms), len(ids)))
        for row, (_, _, wastes) in enumerate(potential.terms):
            for w, cost in wastes:
                costs[row, self.index[w]] = cost
        self.costs = costs
        self.width = BASE_FEATURES
        if feature_set == "economic":
            self.width += ECONOMIC_FEATURES
            ore_cones = [self.row_of[ore] for ore, _, _ in potential.terms]
            self.required = members[ore_cones]
            # In a closed extraction, any pending predecessor implies its ore is still pending.
            useful = self.required.any(axis=0)
            self.required_waste = np.where(useful & (self.value < 0), -self.value, 0.0)
            self.other_waste = np.where(~useful & (self.value < 0), -self.value, 0.0)
            self.required_usage = useful * self.usage
            self.ore_usage = self.usage[self.ore_rows]
        elif feature_set != "base":
            raise ValueError("feature_set debe ser base o economic")

    def _economic(self, state, pending, chosen, chosen_used, discount, advance, features):
        """Measure physical access and the timing of individually available ore opportunities."""
        count = len(chosen)
        capacity = self.parameters.capacity
        # The last mask is the state before extraction, also the physical state after ADVANCE.
        masks = np.empty((count + 1, len(pending)))
        masks[:count] = pending - chosen
        masks[count] = pending
        # A remaining cone of size one contains just its ore. Already mined ore is excluded.
        accessible = (masks @ self.required.T == 1) & (masks[:, self.ore_rows] > 0)
        newly_open = accessible[:count] & ~accessible[count]
        unit = discount / self.scale
        features[:count, 10] = (chosen @ self.required_waste) * unit
        features[:count, 11] = (chosen @ self.other_waste) * unit
        features[:count, 12] = (newly_open @ self.ore_values) * unit

        fits = accessible.copy()
        if capacity is not None:
            remaining = max(0.0, capacity - state.used)
            free = np.maximum(0.0, remaining - chosen_used)
            features[:count, 13] = free / capacity
            room = np.append(free, remaining)[:, None]
            fits &= self.ore_usage <= room + capacity * 1e-12
            # Count shared predecessors once when measuring capacity pressure.
            demand = masks @ self.required_usage
            later = self.parameters.periods - state.period - 1
            features[:count, 14] = np.maximum(demand[:count] - free - later * capacity, 0) / capacity
            if advance:
                features[count, 13] = 1.0
                features[count, 14] = max(demand[count] - later * capacity, 0) / capacity

        available = fits @ self.ore_values
        features[:count, 15] = available[:count] * unit
        # Opportunity cost excludes ore earned by this action. In the last period a
        # displaced block loses its full value, otherwise only one period of discount.
        next_unit = unit / (1 + self.parameters.discount_rate)
        delay = unit - next_unit if advance else unit
        displaced = fits[count] & ~fits[:count] & (masks[:count, self.ore_rows] > 0)
        features[:count, 16] = (displaced @ self.ore_values) * delay
        if advance:
            next_fits = accessible[count].copy()
            if capacity is not None:
                next_fits &= self.ore_usage <= capacity * (1 + 1e-12)
            features[count, 15] = (next_fits @ self.ore_values) * next_unit
            features[count, 16] = available[count] * delay

    def pending(self, state: State) -> np.ndarray:
        mask = np.ones(len(self.index))
        if state.extracted:
            mask[[self.index[i] for i in state.extracted]] = 0.0
        return mask

    def potential(self, pending: np.ndarray) -> np.ndarray:
        """Undiscounted shared-waste potential of one pending mask (1-D) or of several (rows)."""
        pending = np.atleast_2d(pending)
        net = self.ore_values[None, :] - pending @ self.costs.T
        alive = pending[:, self.ore_rows]
        return (np.maximum(net, 0.0) * alive).sum(axis=1)

    def __call__(self, state: State) -> tuple[tuple, np.ndarray]:
        """(actions, features): every action of the view (action_space) except STOP, one row each."""
        if state.terminal:
            return (), np.zeros((0, self.width))
        parameters = self.parameters
        pending = self.pending(state)
        if self.action_space != "cursor":
            cone = self.members * pending[None, :]            # pending blocks of each candidate's cone
            alive = pending[[self.index[b] for b in self.candidates]] > 0
            if self.action_space == "mineral":
                alive &= self.target_is_ore
            used = cone @ self.usage
            if parameters.capacity is None:
                fits = np.ones(len(self.candidates), dtype=bool)
            else:
                total = state.used + used
                fits = (total <= parameters.capacity) | np.isclose(total, parameters.capacity, rtol=1e-12, atol=0)
            rows = np.flatnonzero(alive & fits)
            chosen, chosen_used = cone[rows], used[rows]
            actions = [self.candidates[r] for r in rows]
            advance = state.period + 1 < parameters.periods
        else:  # cursor: the moves of MineEnv.actions, each described by the cone of the block it reaches
            legal = self.env.actions(state)
            actions = [a for a in legal if a not in (ADVANCE, STOP)]
            rows = np.array([self.row_of[self.env.destination(state, a)] for a in actions], dtype=int)
            chosen = self.members[rows] * pending[None, :]
            chosen_used = chosen @ self.usage
            advance = ADVANCE in legal
        discount = 1.0 / (1.0 + parameters.discount_rate) ** state.period
        phi_now = float(self.potential(pending)[0])
        done = len(state.extracted) / self.reachable
        features = np.zeros((len(rows) + 1, self.width))
        if len(rows):
            after = self.potential(pending[None, :] - chosen)
            features[:len(rows), 0] = (chosen @ self.value) * discount / self.scale
            features[:len(rows), 1] = (after - phi_now) * discount / self.scale
            features[:len(rows), 2] = (chosen @ self.ore_value) * discount / self.scale
            features[:len(rows), 3] = chosen.sum(axis=1) / self.reachable
            features[:len(rows), 4] = self.depth[rows]
            if parameters.capacity is not None:
                features[:len(rows), 5] = (state.used + chosen_used) / parameters.capacity
            features[:len(rows), 6] = state.period / parameters.periods
            features[:len(rows), 7] = done
            features[:len(rows), 8] = phi_now * discount / self.scale
        if advance:
            next_discount = discount / (1.0 + parameters.discount_rate)
            features[len(rows), 6:10] = ((state.period + 1) / parameters.periods, done,
                                         phi_now * next_discount / self.scale, 1)
            actions.append(ADVANCE)
        else:
            features = features[:len(rows)]
        if self.width > BASE_FEATURES:
            self._economic(state, pending, chosen, chosen_used, discount, advance, features)
        return tuple(actions), features


@register("dqn", params=DQNParams)
class DQNEstimator(MineEstimator):
    cost_unit = "transitions"

    def __init__(self, gamma=1.0, epsilon=0.3, epsilon_schedule="constant", transitions=20_000,
                 policy_rollouts=20, hidden_units=32, hidden_layers=2, learning_rate=0.001, batch_size=32,
                 replay_size=10_000, warmup=1_000, train_every=1, target_update=500, action_space="cone",
                 random_state=0, feature_set="base", stop_on_tie=False, exploration="uniform"):
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_schedule = epsilon_schedule
        self.transitions = transitions
        self.policy_rollouts = policy_rollouts
        self.hidden_units = hidden_units
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.replay_size = replay_size
        self.warmup = warmup
        self.train_every = train_every
        self.target_update = target_update
        self.action_space = action_space
        self.random_state = random_state
        self.stop_on_tie = stop_on_tie
        self.exploration = exploration
        self.feature_set = feature_set

    # --- contract -------------------------------------------------------------------------

    def fit(self, instance: MineInstance) -> "DQNEstimator":
        self._check_params()
        env = MineEnv(instance.mine, instance.problem, instance.precedences, instance.environment,
                      self.action_space)
        potential = SharedWastePotential(env.blocks, env.cones, instance.problem.discount_rate)
        economics = ConeEconomics(env, potential)
        self.features_ = ConeFeatures(env, potential, self.action_space, self.feature_set)
        self.rng_ = random.Random(self.random_state)
        self._replay_rng = np.random.default_rng(self.random_state)
        self.network_ = MLPRegressor(hidden_layer_sizes=(self.hidden_units,) * self.hidden_layers,
                                     activation="relu", solver="adam", learning_rate_init=self.learning_rate,
                                     batch_size=self.batch_size, shuffle=False, random_state=self.random_state)
        self._target = None
        self.target_syncs_ = []
        self._fitted = False
        self.n_updates_ = 0
        replay = deque(maxlen=self.replay_size)  # (features of the action, scaled reward, next features | None)
        self.monitor_ = PolicyMonitor(instance, self.action_space, self.transitions)
        best = self._start_trace(instance, self._counters(0, env))

        def rollout(evaluation_env, index):
            return self._policy_rollout(evaluation_env, instance, index)

        history, transitions = [], 0
        while transitions < self.transitions:
            episode = len(history)
            state = env.initial_state()
            actions, rows = self.features_(state)
            extractions, total, steps, end = [], 0.0, 0, None
            while transitions < self.transitions:
                if steps >= instance.environment.max_steps:
                    end = "episode_cap"
                    break
                choice = None
                if actions:
                    epsilon = epsilon_at(self.epsilon_schedule, self.epsilon, transitions, self.transitions)
                    explore = transitions < self.warmup or self.rng_.random() < epsilon
                    if explore and self.exploration == "economic":
                        choice = actions.index(economics.explore(state, actions, self.rng_))
                    elif explore:
                        choice = self.rng_.randrange(len(actions))
                    else:
                        choice = self._greedy(rows, self.rng_)
                action = STOP if choice is None else actions[choice]
                step = env.view_step(state, action)
                transitions += 1
                steps += 1
                if step.extracted:
                    extractions.extend(Extraction(i, step.state.period) for i in step.extracted)
                    total += step.reward
                    counters = self._counters(transitions, env)
                    if self._offer(counters, total):
                        best = total, Plan(tuple(extractions)), episode, steps
                next_actions, next_rows = self.features_(step.state)
                if choice is not None:
                    replay.append((rows[choice], step.reward / self.features_.scale,
                                   None if step.terminal else next_rows))
                # STOP has a known value and no feature row, but still ticks both schedules.
                if transitions >= self.warmup and transitions % self.train_every == 0 and len(replay) >= self.batch_size:
                    self._train(replay)
                if self._fitted and (self._target is None or transitions % self.target_update == 0):
                    self._target = copy.deepcopy(self.network_)
                    self.target_syncs_.append(transitions)
                if transitions in self.monitor_.points:
                    self.policy_ = self.monitor_.evaluate(self, transitions, rollout)
                state, actions, rows = step.state, next_actions, next_rows
                if step.terminal:
                    end = step.reason
                    break
            if end is None:
                end = "budget"
            plan = Plan(tuple(extractions))
            final = checked_evaluation(instance, plan)
            if not same_value(total, final.npv):
                raise RuntimeError("Las recompensas del episodio no coinciden con el VAN de su plan")
            history.append(EpisodeRecord(episode, steps, final.npv, end))
        best_evaluation = checked_evaluation(instance, best[1])
        if not same_value(best_evaluation.npv, best[0]):
            raise RuntimeError("El mejor plan observado no coincide con su VAN verificado")
        self.instance_ = instance
        self.history_ = tuple(history)
        self.best_observed_ = ObservedPlan(best[1], best_evaluation, best[2], best[3])
        self.trace_ = tuple(self._trace)
        self.counters_ = self._counters(transitions, env)  # policy calls use a separate simulator
        self.n_transitions_ = transitions
        return self

    def predict(self, instance: MineInstance) -> Plan:
        check_is_fitted(self, "best_observed_")
        self._check_instance(instance)
        return self.best_observed_.plan

    def diagnostics(self) -> dict:
        check_is_fitted(self, "best_observed_")
        values = [r.evaluation.npv for r in self.policy_]
        best = self.best_observed_
        loss = getattr(self.network_, "loss_", None)
        return {
            "training": {"transitions": self.n_transitions_, "episodes": len(self.history_),
                         "episode_ends": dict(sorted(Counter(e.end for e in self.history_).items())),
                         "target_syncs": self.target_syncs_,
                         "network_updates": self.n_updates_,
                         "last_loss": None if loss is None or not math.isfinite(loss) else float(loss)},
            "best_checkpoint": self.monitor_.best,
            "best_observed": {"npv": best.evaluation.npv, "episode": best.episode, "step": best.step,
                              "blocks": len(best.plan.extractions)},
            "policy": {"protected_npv_mean": mean(r.protected_evaluation.npv for r in self.policy_),
                       "rollouts": len(values), "npv_mean": mean(values), "npv_min": min(values),
                       "npv_max": max(values),
                       "episode_cap_rollouts": sum(r.end == "episode_cap" for r in self.policy_)},
        }

    def save_artifacts(self, folder: Path) -> None:
        check_is_fitted(self, "best_observed_")
        self.monitor_.save(self, Path(folder))

    def compare_reference(self, reference_npv: float) -> dict[str, int]:
        check_is_fitted(self, "best_observed_")
        matches = sum(same_value(r.evaluation.npv, reference_npv) for r in self.policy_)
        return {"policy_matches": matches, "policy_rollouts": len(self.policy_),
                "policy_always_matches": int(matches == len(self.policy_))}

    # --- network --------------------------------------------------------------------------

    def q_values(self, rows: np.ndarray, network=None) -> np.ndarray:
        """Q of every row; 0 before the first update (the network does not exist yet)."""
        network = self.network_ if network is None else network
        if not self._fitted or len(rows) == 0:
            return np.zeros(len(rows))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return network.predict(rows)

    def _greedy(self, rows: np.ndarray, rng: random.Random) -> int | None:
        """Index of the action of highest Q, or None for STOP (value 0); ties at random."""
        values = self.q_values(rows)
        best = max(0.0, float(values.max())) if len(values) else 0.0
        tied = [n for n, v in enumerate(values) if v == best]
        if best == 0.0:
            tied.append(None)  # STOP is worth exactly 0
        return tied[rng.randrange(len(tied))]

    def policy_weights(self):
        return {
            "scale": self.features_.scale,
            "coefs": [layer.tolist() for layer in getattr(self.network_, "coefs_", ())],
            "intercepts": [bias.tolist() for bias in getattr(self.network_, "intercepts_", ())],
        }

    def _bootstrap(self, rows, target_network, lengths):
        values = self.q_values(rows, target_network)
        start = 0
        for length in lengths:
            yield max(0.0, float(values[start:start + length].max()))
            start += length

    def _train(self, replay: deque):
        picks = self._replay_rng.choice(len(replay), size=self.batch_size, replace=False)
        batch = [replay[int(i)] for i in picks]
        x = np.stack([features for features, _, _ in batch])
        targets = np.array([reward for _, reward, _ in batch])
        if self._fitted and self.gamma > 0:
            following = [(n, rows) for n, (_, _, rows) in enumerate(batch) if rows is not None and len(rows)]
            if following:
                stacked = np.concatenate([rows for _, rows in following])
                lengths = [len(rows) for _, rows in following]
                estimates = self._bootstrap(stacked, self._target, lengths)
                for (n, _), estimate in zip(following, estimates, strict=True):
                    targets[n] += self.gamma * estimate
        predictions = self.q_values(x)
        scale = self.features_.scale
        self.monitor_.observe(len(x), float(predictions.sum()) * scale,
                              float(np.abs(targets - predictions).sum()) * scale)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.network_.partial_fit(x, targets)
        self._fitted = True
        self.n_updates_ += 1

    def _counters(self, transitions: int, env: MineEnv) -> dict[str, int]:
        return {"transitions": transitions, "simulator_calls": env.calls, "updates": self.n_updates_}

    def _policy_rollout(self, env: MineEnv, instance: MineInstance, rollout: int) -> PolicyRollout:
        prefix = PolicyPrefix(env)
        rng = random.Random(f"{self.random_state}:policy:{rollout}")  # never touches the training RNG
        state, extractions, steps, ties, end = env.initial_state(), [], 0, 0, "episode_cap"
        while steps < instance.environment.max_steps:
            actions, rows = self.features_(state)
            values = self.q_values(rows)
            best = max(0.0, float(values.max())) if len(values) else 0.0
            ties += sum(1 for v in values if v == best) + (best == 0.0) > 1
            stop = self.stop_on_tie and best == 0.0
            choice = self._greedy(rows, rng) if actions and not stop else None
            step = env.view_step(state, STOP if choice is None else actions[choice])
            steps += 1
            extractions.extend(Extraction(i, step.state.period) for i in step.extracted)
            prefix.observe(extractions)
            state = step.state
            if step.terminal:
                end = step.reason
                break
        plan = Plan(tuple(extractions))
        return PolicyRollout(rollout, plan, checked_evaluation(instance, plan), steps, end, ties, 0, 0,
                             *prefix.result(instance, plan))
