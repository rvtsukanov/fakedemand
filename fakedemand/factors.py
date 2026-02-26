from fakedemand.core import Factor
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

from functools import reduce
from operator import mul, add

import datetime
from fakedemand._types import Probability, Precision, Number, Coefficient

class OOS(Factor):
    name = 'oos'
    base = 10

    previous_plug_in_dependencies: Optional[List] = []
    previous_plug_in_applier: Optional[Dict] = {}

    def __init__(self, proba_oos: Probability,
                 precision: Precision = 2):
        super().__init__()
        self.proba_oos = 1 - proba_oos
        self.precision = precision

    def build_own_values(self):
        mask = np.random.binomial(self.base ** self.precision, self.proba_oos,
                                  self.num_points) / self.base ** self.precision
        return np.where(mask > self.proba_oos, 1, mask)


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
        return k * np.arange(0, self.num_points) + b


class ChangePoints(Factor):
    name = 'changepoints'

    def __init__(self,
                 num_change_points: Number = 3,
                 min_level: Coefficient = 0.5,
                 max_level: Coefficient = 2):
        super().__init__()
        self.num_change_points = num_change_points
        self.min_level = min_level
        self.max_level = max_level

    def time_intervals(self):
        quotient = int(np.floor(self.num_points / self.num_change_points))
        return np.random.permutation(
            [quotient] * (self.num_change_points - 1) + [self.num_points - quotient * (self.num_change_points - 1)])

    def build_own_values(self):
        return np.array(
            reduce(add, [[np.random.uniform(self.min_level, self.max_level)] * i for i in self.time_intervals()]))


class Seasonality(Factor):
    name = 'seasonality'

    def __init__(self, peaks: List[str] = ['july'], amplitude: float = 0.2, phase_shift: float = 0.0):
        """
        Initialize Seasonality factor with custom peaks.
        
        Args:
            peaks: List of peak specifications. Can include:
                - Month names: 'january', 'february', ..., 'december'
                - Day names: 'monday', 'tuesday', ..., 'sunday'
                - Quarter names: 'q1', 'q2', 'q3', 'q4'
                - Special: 'year_start', 'year_end', 'mid_year'
            amplitude: Amplitude of the seasonality (0.0 to 1.0)
            phase_shift: Phase shift in radians (0.0 to 2*pi)
        """
        self.peaks = [peak.lower() for peak in peaks] if isinstance(peaks, list) else [peaks.lower()]
        self.amplitude = amplitude
        self.phase_shift = phase_shift
        super().__init__()

    def _get_month_offset(self, month_name: str) -> float:
        """Get the offset for a given month (0-11)."""
        month_map = {
            'january': 0, 'february': 1, 'march': 2, 'april': 3,
            'may': 4, 'june': 5, 'july': 6, 'august': 7,
            'september': 8, 'october': 9, 'november': 10, 'december': 11
        }
        return month_map.get(month_name, 0)

    def _get_day_offset(self, day_name: str) -> float:
        """Get the offset for a given day of week (0-6, Monday=0)."""
        day_map = {
            'monday': 0, 'tuesday': 1, 'wednesday': 2, 'thursday': 3,
            'friday': 4, 'saturday': 5, 'sunday': 6
        }
        return day_map.get(day_name, 0)

    def _get_quarter_offset(self, quarter_name: str) -> float:
        """Get the offset for a given quarter (0-3)."""
        quarter_map = {'q1': 0, 'q2': 1, 'q3': 2, 'q4': 3}
        return quarter_map.get(quarter_name, 0)

    def _get_special_offset(self, special_name: str) -> float:
        """Get the offset for special periods."""
        special_map = {
            'year_start': 0.0,
            'mid_year': 0.5,
            'year_end': 1.0
        }
        return special_map.get(special_name, 0.0)

    def _calculate_peak_offset(self, peak: str) -> float:
        """Calculate the offset for a given peak specification."""
        if peak in ['january', 'february', 'march', 'april', 'may', 'june', 
                   'july', 'august', 'september', 'october', 'november', 'december']:
            return self._get_month_offset(peak) / 12.0
        elif peak in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']:
            return self._get_day_offset(peak) / 7.0
        elif peak in ['q1', 'q2', 'q3', 'q4']:
            return self._get_quarter_offset(peak) / 4.0
        elif peak in ['year_start', 'mid_year', 'year_end']:
            return self._get_special_offset(peak)
        else:
            raise ValueError(f"Unknown peak specification: {peak}")

    def _get_frequency_multiplier(self, peak: str) -> float:
        """Get the frequency multiplier based on the peak type and date frequency."""
        freq = self.date_freq.lower()
        
        # Monthly peaks
        if peak in ['january', 'february', 'march', 'april', 'may', 'june', 
                   'july', 'august', 'september', 'october', 'november', 'december']:
            if 'd' in freq or 'w' in freq:
                return 12.0  # Monthly frequency for daily/weekly data
            elif 'm' in freq:
                return 1.0   # Monthly frequency for monthly data
            else:
                return 12.0  # Default to monthly
        
        # Weekly peaks
        elif peak in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']:
            if 'd' in freq:
                return 7.0   # Weekly frequency for daily data
            elif 'w' in freq:
                return 1.0   # Weekly frequency for weekly data
            else:
                return 7.0   # Default to weekly
        
        # Quarterly peaks
        elif peak in ['q1', 'q2', 'q3', 'q4']:
            if 'd' in freq or 'w' in freq:
                return 4.0   # Quarterly frequency for daily/weekly data
            elif 'm' in freq:
                return 4.0   # Quarterly frequency for monthly data
            else:
                return 4.0   # Default to quarterly
        
        # Yearly peaks
        elif peak in ['year_start', 'mid_year', 'year_end']:
            return 1.0  # Yearly frequency
        
        else:
            return 1.0  # Default frequency

    def build_own_values(self):
        """
        Build seasonality values based on multiple peaks and date frequency.
        """
        values = np.ones(self.num_points)
        
        for peak in self.peaks:
            # Calculate the base offset for this peak
            peak_offset = self._calculate_peak_offset(peak)
            frequency_multiplier = self._get_frequency_multiplier(peak)
            
            # Create the seasonal pattern
            t = np.linspace(0, 2 * np.pi, self.num_points)
            
            # Apply frequency multiplier and offset
            seasonal_pattern = self.amplitude * np.sin(
                frequency_multiplier * t + 
                2 * np.pi * peak_offset + 
                self.phase_shift
            ) + 1
            
            # Combine with existing values (multiplicative combination)
            values *= seasonal_pattern
        
        return values

    def get_peak_info(self) -> Dict[str, Any]:
        """Get information about the configured peaks."""
        peak_info = {}
        for peak in self.peaks:
            offset = self._calculate_peak_offset(peak)
            frequency = self._get_frequency_multiplier(peak)
            peak_info[peak] = {
                'offset': offset,
                'frequency': frequency,
                'phase': 2 * np.pi * offset + self.phase_shift
            }
        return peak_info


class NewTrend(Factor):
    def __init__(self, delta=0.2):
        self.delta = delta


    def build_own_values(self):
        return np.linspace(0, self.num_points)


class Sales(Factor):
    name = 'sales'

    previous_plug_in_dependencies: Optional[List] = []
    previous_plug_in_applier: Optional[Dict] = {OOS: mul, LinearTrend: mul, ChangePoints: mul,
                                                Seasonality: mul}

    def __init__(self, level: float,
                 scale: float):
        super().__init__()
        self.level = level
        self.scale = scale

    def build_own_values(self):
        return np.random.normal(self.level, self.scale, self.num_points)



class Constant(Factor):
    name = 'constant'
    def __init__(self, value):
        self.value = value

    def build_own_values(self):
        return np.array([self.value] * self.num_points)


class Multiplier(Constant):

    def __init__(self, value):
        self.value = value
