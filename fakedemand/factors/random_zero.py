"""
RandomZero factor for fakedemand.

This factor randomly generates contiguous periods (blocks) with 0 own values.
"""

from fakedemand.core import Factor
from typing import Optional, List, Union
import numpy as np
from datetime import date


class RandomZero(Factor):
    name = 'random_zero'
    
    def __init__(self, 
                 zero_periods: Optional[List[Union[tuple, date]]] = None,
                 num_random_zero_periods: int = 3,
                 min_zero_length: int = 2,
                 max_zero_length: int = 5,
                 non_zero_value: float = 1.0,
                 random_seed: Optional[int] = None):
        """
        Initialize the RandomZero factor.
        
        Args:
            zero_periods: List of zero periods. Can be:
                - List of (start_date, end_date) tuples
                - List of specific dates (single-day zeros)
                - None for random generation
            num_random_zero_periods: Number of random zero periods to generate (default: 3)
            min_zero_length: Minimum length of random zero periods (default: 2)
            max_zero_length: Maximum length of random zero periods (default: 5)
            non_zero_value: Value to use for non-zero periods (default: 1.0)
            random_seed: Random seed for reproducible results
        """
        self.zero_periods_input = zero_periods
        self.num_random_zero_periods = num_random_zero_periods
        self.min_zero_length = min_zero_length
        self.max_zero_length = max_zero_length
        self.non_zero_value = non_zero_value
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        super().__init__()

    def _generate_random_zero_periods(self) -> List[tuple]:
        """Generate random zero periods (contiguous blocks)."""
        if self.num_random_zero_periods <= 0:
            return []
        
        zero_periods = []
        
        for _ in range(self.num_random_zero_periods):
            # Random start position
            start_idx = np.random.randint(0, self.num_points)
            
            # Random length
            zero_length = np.random.randint(self.min_zero_length, self.max_zero_length + 1)
            
            # Calculate end position
            end_idx = min(start_idx + zero_length - 1, self.num_points - 1)
            
            zero_periods.append((start_idx, end_idx))
        
        return zero_periods

    def _parse_zero_periods(self) -> List[tuple]:
        """Parse zero periods from various input formats."""
        if self.zero_periods_input is None:
            return self._generate_random_zero_periods()
        
        zero_periods = []
        
        for period in self.zero_periods_input:
            if isinstance(period, tuple) and len(period) == 2:
                # Period is already a (start, end) tuple
                start_date, end_date = period
                start_idx = self._date_to_index(start_date)
                end_idx = self._date_to_index(end_date)
                zero_periods.append((start_idx, end_idx))
                
            elif isinstance(period, date):
                # Single date - create single-day zero
                zero_idx = self._date_to_index(period)
                zero_periods.append((zero_idx, zero_idx))
                
            else:
                raise ValueError(f"Invalid zero period format: {period}. "
                               f"Expected (start_date, end_date) tuple or date object.")
        
        return zero_periods

    def _date_to_index(self, target_date: date) -> int:
        """Convert a date to the corresponding index in the date range."""
        date_range = self.date_range
        
        # Find the closest date in the range
        date_diffs = np.abs([(d.date() - target_date).days for d in date_range])
        closest_idx = np.argmin(date_diffs)
        
        return closest_idx

    def build_own_values(self):
        """
        Build values with contiguous blocks of zeros.
        
        Returns:
            Array of values where zero periods have value 0.0
            and non-zero periods have value non_zero_value
        """
        self.zero_periods = self._parse_zero_periods()
        values = np.full(self.num_points, self.non_zero_value)
        
        # Apply zero periods
        for start_idx, end_idx in self.zero_periods:
            # Ensure indices are within bounds
            start_idx = max(0, min(start_idx, self.num_points - 1))
            end_idx = max(0, min(end_idx, self.num_points - 1))
            
            # Set to 0 for the zero period
            values[start_idx:end_idx + 1] = 0.0
        
        return np.round(values, 3)

