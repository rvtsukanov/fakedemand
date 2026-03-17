"""
Linear Trend factor for fakedemand.

This factor creates linear trends with configurable direction and magnitude.
"""

from fakedemand.core import Factor
import numpy as np


class LinearTrend(Factor):
    name = 'trend'

    def __init__(self, descend=True, delta=0.5):
        self.descend = descend
        self.delta = delta

        if self.delta > 1 or self.delta < 0:
            raise ValueError('delta parameter should be (0, 1)')

        super().__init__()

    @property
    def limit_constraints(self):
        return (self.rmin - self.rmax) / self.num_points, (self.rmax - self.lmin) / self.num_points

    def build_own_values(self):
        sign = -1 if self.descend else 1
        k = sign * 2 * self.delta / self.num_points
        b = 1 + -1 * sign * self.delta
        return np.round(k * np.arange(0, self.num_points) + b, 3)

    def feature_view(self):
        label = 'DOWN' if self.descend else 'UP'
        return np.array([label] * self.num_points, dtype=object)
