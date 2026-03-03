"""
Constant factor for fakedemand.

This factor creates constant values across all time points.
"""

from fakedemand.core import Factor
import numpy as np


class Constant(Factor):
    name = 'constant'
    
    def __init__(self, value):
        self.value = value
        super().__init__()

    def build_own_values(self):
        arr = np.array([self.value] * self.num_points, dtype=float)
        return np.round(arr, 3)

    def feature_view(self):
        arr = np.array([self.value] * self.num_points, dtype=float)
        return np.round(arr, 3)


class Multiplier(Constant):
    """Multiplier factor that inherits from Constant."""
    
    def __init__(self, value):
        self.value = value
        super().__init__(value)


class Mock(Constant):
    name = 'mock'
    def __init__(self):
        super().__init__(1.0)

    def build_own_values(self):
        return np.array([self.value] * self.num_points)

    def feature_view(self):
        return np.array([1] * self.num_points)