"""
Out of Stock (OOS) factor for fakedemand.

This factor simulates out-of-stock scenarios with configurable probability.
"""

from fakedemand.core import Factor
from typing import Optional, List, Dict
import numpy as np
from fakedemand._types import Probability, Precision


class OOS(Factor):
    name = 'oos'
    base = 10

    previous_plug_in_dependencies: Optional[List] = []
    previous_plug_in_applier: Optional[Dict] = {}

    def __init__(self, proba_oos: Probability,
                 precision: Precision = 2):
        self.proba_oos = 1 - proba_oos
        self.precision = precision
        super().__init__()

    def build_own_values(self):
        mask = np.random.binomial(self.base ** self.precision, self.proba_oos,
                                  self.num_points) / self.base ** self.precision
        result = np.where(mask > self.proba_oos, 1, mask)
        return np.round(result, 3)
