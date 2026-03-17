"""
Sales factor for fakedemand.

This factor creates sales patterns with configurable level and scale.
"""

from ast import Constant
from fakedemand.core import Factor
from typing import Optional, List, Dict
import numpy as np
from operator import mul

# Import the required factors for dependencies
from .oos import OOS
from .linear_trend import LinearTrend
from .change_points import ChangePoints
from .seasonality import Seasonality
from .promo import Promo
from .elasticity import Elasticity
from .constant import Mock
from .random_zero import RandomZero

class Sales(Factor):
    name = 'sales'

    previous_plug_in_dependencies: Optional[List] = []
    previous_plug_in_applier: Optional[Dict] = {OOS: mul, LinearTrend: mul, ChangePoints: mul,
                                                Seasonality: mul, Promo: mul, Elasticity: mul, Mock: mul, RandomZero: mul}

    def __init__(self, level: float,
                 scale: float):
        self.level = level
        self.scale = scale
        super().__init__()

    def build_own_values(self):
        return np.round(np.random.normal(self.level, self.scale, self.num_points)).astype(int)

    def apply(self):
        super().apply()
        self.processed_values = np.round(self.processed_values).astype(int)
        return self.processed_values

    def feature_view(self):
        """Return sales values as-is (no type conversion)."""
        return self.processed_values
    
