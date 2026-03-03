"""
Elasticity factor for fakedemand.

This factor creates elasticity effects, typically representing price elasticity
or other demand sensitivity to changes in external factors.
"""

from fakedemand.core import Factor
from typing import Optional, List, Dict
import numpy as np


class Elasticity(Factor):
    name = 'elasticity'
    
    # Define dependencies and how to apply them if needed
    previous_plug_in_dependencies: Optional[List] = []
    previous_plug_in_applier: Optional[Dict] = {}
    
    def __init__(self, pow: float = 0.4, shift: float = 2):
        self.price_list = np.array([9.99, 19.99, 29.99, 39.99, 49.99, 59.99, 69.99, 79.99, 89.99, 99.99])
        self.probs = np.array([0.01, 0.02, 0.03, 0.1, 0.5, 0.18, 0.1, 0.03, 0.02, 0.01])
        self.base_price = 49.99
        self.pow = pow
        self.shift = shift

        self.q_p = lambda p: -p ** self.pow + self.shift

        super().__init__()

    def build_own_values(self):
        self.price_samples = np.round(np.random.choice(self.price_list, size=self.num_points, p=self.probs), 3)
        return np.round(self.q_p(self.price_samples / self.base_price), 3)


    def feature_view(self):
        return np.round(self.price_samples, 3) 