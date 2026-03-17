"""
Change Points factor for fakedemand.

This factor creates change points with configurable levels and timing.
"""

from fakedemand.core import Factor
from typing import Optional, List, Dict
import numpy as np
from fakedemand._types import Number, Coefficient
from functools import reduce
from operator import add


class ChangePoints(Factor):
    name = 'changepoints'

    def __init__(self,
                 num_change_points: Number = 3,
                 min_level: Coefficient = 0.5,
                 max_level: Coefficient = 2):
        self.num_change_points = num_change_points
        self.min_level = min_level
        self.max_level = max_level
        super().__init__()

    def time_intervals(self):
        quotient = int(np.floor(self.num_points / self.num_change_points))
        return np.random.permutation(
            [quotient] * (self.num_change_points - 1) + [self.num_points - quotient * (self.num_change_points - 1)])

    def build_own_values(self):
        result = np.array(
            reduce(add, [[np.random.uniform(self.min_level, self.max_level)] * i for i in self.time_intervals()]))
        return np.round(result, 3)
