"""Double DQN uses the online network for selection and the frozen target for evaluation."""

import numpy as np

from src.models.dqn import DQNEstimator, DQNParams
from src.models.register import register


@register("double_dqn", params=DQNParams)
class DoubleDQNEstimator(DQNEstimator):
    def _bootstrap(self, rows, target_network, lengths):
        online = self.q_values(rows)
        frozen = self.q_values(rows, target_network)
        start = 0
        for length in lengths:
            index = start + int(np.argmax(online[start:start + length]))
            # STOP wins a zero tie. A selected extraction can have a negative target value.
            yield float(frozen[index]) if online[index] > 0 else 0.0
            start += length
