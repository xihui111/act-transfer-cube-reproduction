"""Causal action-chunk ensemble. NumPy only; zero predictions remain valid."""
from collections import deque
import math
import numpy as np


class TemporalEnsembler:
    def __init__(self, chunk_size=100, action_dim=14, decay=0.01):
        if type(chunk_size) is not int or chunk_size <= 0 or type(action_dim) is not int or action_dim <= 0:
            raise ValueError('Positive integer chunk_size/action_dim required')
        if not math.isfinite(decay) or decay < 0:
            raise ValueError('Finite nonnegative decay required')
        self.chunk_size, self.action_dim, self.decay = chunk_size, action_dim, float(decay)
        self.reset()

    def reset(self):
        self._chunks = deque(maxlen=self.chunk_size)
        self._next_step = 0

    def push(self, step, prediction):
        if type(step) is not int or step != self._next_step:
            raise ValueError('Push exactly one prediction for each consecutive step, starting at0')
        chunk = np.asarray(prediction)
        if chunk.shape != (self.chunk_size, self.action_dim) or chunk.dtype != np.float32 or not np.isfinite(chunk).all():
            raise ValueError('Expected finite FP32 [chunk_size, action_dim] prediction')
        self._chunks.append((step, chunk.copy()))
        self._next_step += 1
        origins = np.asarray([s for s, _ in self._chunks], dtype=np.int32)
        offsets = step - origins
        if not ((origins <= step) & (offsets >= 0) & (offsets < self.chunk_size)).all():
            raise ValueError('Invalid causal/horizon index')
        candidates = np.stack([values[step - s] for s, values in self._chunks])
        # Match official source ordering: oldest candidate first, with the largest weight.
        weights = np.exp(-self.decay * np.arange(len(origins), dtype=np.float64))
        weights /= weights.sum()
        action = (candidates.astype(np.float64) * weights[:, None]).sum(axis=0).astype(np.float32)
        if not np.isfinite(action).all():
            raise ValueError('Nonfinite aggregated action')
        padded_origins = np.full(self.chunk_size, -1, dtype=np.int32)
        padded_offsets = np.full(self.chunk_size, -1, dtype=np.int32)
        padded_weights = np.zeros(self.chunk_size, dtype=np.float64)
        padded_origins[:len(origins)], padded_offsets[:len(origins)] = origins, offsets
        padded_weights[:len(origins)] = weights
        return action, {'count': len(origins), 'origin_steps': padded_origins,
                        'offsets': padded_offsets, 'weights': padded_weights}
