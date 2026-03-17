"""
New Trend factor for fakedemand.

This factor creates a simple linear trend from 0 to num_points.
"""

from fakedemand.core import Factor
import numpy as np


class NewTrend(Factor):
    def __init__(self, delta=0.2):
        self.delta = delta
        super().__init__()

    def build_own_values(self):
        return np.round(np.linspace(0, self.num_points), 3)
