"""
Promo factor for fakedemand.

Simple promo factor that creates promotional periods with elevated values.
"""

from fakedemand.core import Factor
from typing import List, Optional, Union
import numpy as np
from datetime import date, datetime


class Promo(Factor):
    name = 'promo'

    def __init__(self, 
                 promo_value: float = 2.0,
                 promo_periods: Optional[List[Union[tuple, date]]] = None,
                 num_random_promos: int = 3,
                 min_promo_length: int = 2,
                 max_promo_length: int = 5,
                 random_seed: Optional[int] = None):
        """
        Initialize Promo factor.
        
        Args:
            promo_value: Multiplier value during promotional periods (default: 2.0)
            promo_periods: List of promotional periods. Can be:
                - List of (start_date, end_date) tuples
                - List of specific dates (single-day promos)
                - None for random generation
            num_random_promos: Number of random promotional periods to generate (default: 3)
            min_promo_length: Minimum length of random promo periods (default: 2)
            max_promo_length: Maximum length of random promo periods (default: 5)
            random_seed: Random seed for reproducible random promo generation
        """
        self.promo_value = promo_value
        self.promo_periods_input = promo_periods  # Store original input
        self.num_random_promos = num_random_promos
        self.min_promo_length = min_promo_length
        self.max_promo_length = max_promo_length
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # super().__init__()
        
        # Parse promo periods after parent initialization

    def _generate_random_promo_periods(self) -> List[tuple]:
        """Generate random promotional periods."""
        if self.num_random_promos <= 0:
            return []
        
        promo_periods = []
        
        for _ in range(self.num_random_promos):
            # Random start position
            start_idx = np.random.randint(0, self.num_points)
            
            # Random length
            promo_length = np.random.randint(self.min_promo_length, self.max_promo_length + 1)
            
            # Calculate end position
            end_idx = min(start_idx + promo_length - 1, self.num_points - 1)
            
            promo_periods.append((start_idx, end_idx))
        
        return promo_periods

    def _parse_promo_periods(self) -> List[tuple]:
        """Parse promotional periods from various input formats."""
        if self.promo_periods_input is None:
            return self._generate_random_promo_periods()
        
        promo_periods = []
        
        for period in self.promo_periods_input:
            if isinstance(period, tuple) and len(period) == 2:
                # Period is already a (start, end) tuple
                start_date, end_date = period
                start_idx = self._date_to_index(start_date)
                end_idx = self._date_to_index(end_date)
                promo_periods.append((start_idx, end_idx))
                
            elif isinstance(period, date):
                # Single date - create single-day promo
                promo_idx = self._date_to_index(period)
                promo_periods.append((promo_idx, promo_idx))
                
            else:
                raise ValueError(f"Invalid promo period format: {period}. "
                               f"Expected (start_date, end_date) tuple or date object.")
        
        return promo_periods

    def _date_to_index(self, target_date: date) -> int:
        """Convert a date to the corresponding index in the date range."""
        date_range = self.date_range
        
        # Find the closest date in the range
        date_diffs = np.abs([(d.date() - target_date).days for d in date_range])
        closest_idx = np.argmin(date_diffs)
        
        return closest_idx

    def build_own_values(self):
        """
        Build promotional values.
        
        Returns:
            Array of values where promo periods have value self.promo_value
            and non-promo periods have value 1.0
        """
        
        self.promo_periods = self._parse_promo_periods()
        values = np.ones(self.num_points)
        
        # Check if promo_periods is set, if not, parse it now
        if not hasattr(self, 'promo_periods'):
            self.promo_periods = self._parse_promo_periods()
        
        # Apply promo periods
        for start_idx, end_idx in self.promo_periods:
            # Ensure indices are within bounds
            start_idx = max(0, min(start_idx, self.num_points - 1))
            end_idx = max(0, min(end_idx, self.num_points - 1))
            
            # Apply promo value to the period
            values[start_idx:end_idx + 1] = self.promo_value
        
        return np.round(values, 3)

    def feature_view(self):
        """
        Return a masked view of the promo factor showing only binary promo flags.
        
        Returns:
            Array of binary values (0 or 1) indicating promo periods
        """
        # Create binary promo flags
        promo_flags = np.zeros(self.num_points)
        
        # Check if promo_periods is set, if not, parse it now
        if not hasattr(self, 'promo_periods'):
            self.promo_periods = self._parse_promo_periods()
        
        # Apply promo periods
        for start_idx, end_idx in self.promo_periods:
            # Ensure indices are within bounds
            start_idx = max(0, min(start_idx, self.num_points - 1))
            end_idx = max(0, min(end_idx, self.num_points - 1))
            
            # Set promo flag to 1 for promo periods
            promo_flags[start_idx:end_idx + 1] = 1
        
        return promo_flags

    def get_promo_info(self) -> dict:
        """Get information about the configured promotional periods."""
        promo_periods = self._parse_promo_periods()
        
        return {
            'promo_value': self.promo_value,
            'num_promo_periods': len(promo_periods),
            'promo_periods': promo_periods,
            'date_range': self.date_range,
            'num_points': self.num_points
        }

    def get_masked_dataframe(self) -> dict:
        """Get a dictionary containing both the original values and masked feature view."""
        return {
            'original_values': self.own_values,
            'feature_view': self.feature_view(),
            'promo_flags': self.feature_view(),  # Alias for clarity
            'date_range': self.date_range
        }