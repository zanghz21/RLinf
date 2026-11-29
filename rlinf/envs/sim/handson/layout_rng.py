# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Batch the scalar-seeded NumPy RandomState streams used by HandsOn resets."""

import numpy as np


class LayoutRandomState:
    """MT19937 with one independent state column per environment."""

    def __init__(self, seeds: np.ndarray) -> None:
        seeds = np.asarray(seeds)
        if seeds.ndim != 1 or not np.issubdtype(seeds.dtype, np.integer):
            raise ValueError("Expected a one-dimensional array of integer layout seeds")
        if np.any(seeds < 0) or np.any(seeds > 0xFFFFFFFF):
            raise ValueError("Layout seeds must lie between 0 and 2**32 - 1")
        # The native scalar implementation is cheaper for one-slot resets.
        self._single = np.random.RandomState(int(seeds[0])) if len(seeds) == 1 else None
        if self._single is None:
            self._state = np.empty((624, len(seeds)), dtype=np.uint32)
            self._state[0] = seeds
            # RandomState seeds each 624-word stream by this recurrence.
            for index in range(1, 624):
                prev = self._state[index - 1]
                self._state[index] = 1812433253 * (prev ^ (prev >> 30)) + index
            self._index = 624

    def _twist(self) -> None:
        state = self._state
        # The in-place MT19937 twist reads 397 words ahead (227 behind
        # after wrapping). Slice lengths keep each source fully updated.
        for start, end, source in ((0, 227, 397), (227, 454, 0), (454, 623, 227)):
            bits = (state[start:end] & 0x80000000) | (
                state[start + 1 : end + 1] & 0x7FFFFFFF
            )
            state[start:end] = (
                state[source : source + end - start]
                ^ (bits >> 1)
                ^ ((bits & 1) * 0x9908B0DF)
            )
        bits = (state[623] & 0x80000000) | (state[0] & 0x7FFFFFFF)
        state[623] = state[396] ^ (bits >> 1) ^ ((bits & 1) * 0x9908B0DF)
        self._index = 0

    def random_sample(self, size: int) -> np.ndarray:
        """Return shape (num_envs, size) with NumPy's 53-bit uniform draws."""
        if self._single is not None:
            return self._single.random_sample(size)[None, :]

        words = np.empty((2 * size, self._state.shape[1]), dtype=np.uint32)
        written = 0
        while written < len(words):
            if self._index == 624:
                self._twist()
            count = min(624 - self._index, len(words) - written)
            words[written : written + count] = self._state[
                self._index : self._index + count
            ]
            self._index += count
            written += count
        words ^= words >> 11
        words ^= (words << 7) & 0x9D2C5680
        words ^= (words << 15) & 0xEFC60000
        words ^= words >> 18
        high = (words[::2] >> 5).astype(np.float64)
        low = words[1::2] >> 6
        return ((high * 67108864.0 + low) * (1.0 / 9007199254740992.0)).T
