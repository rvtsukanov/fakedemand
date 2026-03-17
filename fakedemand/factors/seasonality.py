"""
Seasonality factor for fakedemand.

This factor creates seasonal patterns with custom peaks for months, weeks, quarters, and special periods.
The oscillation frequency is automatically determined based on the date_freq and peak type:
- Monthly peaks: 1 oscillation per year, with peak on the first day of the month
- Day-of-week peaks: 1 oscillation per week  
- Multiple peaks: mix of oscillations
- Custom dates: peaks at specified datetime.date objects
"""

from fakedemand.core import Factor
from typing import List, Dict, Any, Union
import numpy as np
from datetime import date, datetime


class Seasonality(Factor):
    name = 'seasonality'

    def __init__(self, peaks: Union[List[Union[str, date]], Union[str, date]] = ['july'], amplitude: float = 0.2, phase_shift: float = 0.0):
        """
        Initialize Seasonality factor with custom peaks.
        
        Args:
            peaks: List of peak specifications or single peak. Can include:
                - Month names: 'january', 'february', ..., 'december'
                - Day names: 'monday', 'tuesday', ..., 'sunday'
                - Quarter names: 'q1', 'q2', 'q3', 'q4'
                - Special: 'year_start', 'year_end', 'mid_year'
                - Custom dates: datetime.date objects for specific peak dates
            amplitude: Amplitude of the seasonality (0.0 to 1.0)
            phase_shift: Phase shift in radians (0.0 to 2*pi)
        """
        if isinstance(peaks, (str, date)):
            self.peaks = [peaks]
        elif isinstance(peaks, list):
            self.peaks = peaks
        else:
            raise ValueError("peaks must be a string, date, or list of strings/dates")
        
        self.amplitude = amplitude
        self.phase_shift = phase_shift
        
        super().__init__()

    def _get_month_offset(self, month_name: str) -> float:
        """
        Get the offset for a given month (0-11).
        Returns offset for the first day of the month.
        """
        month_map = {
            'january': 0, 'february': 1, 'march': 2, 'april': 3,
            'may': 4, 'june': 5, 'july': 6, 'august': 7,
            'september': 8, 'october': 9, 'november': 10, 'december': 11
        }
        month_idx = month_map.get(month_name, 0)
        # Return the first day of the month (no offset)
        return month_idx

    def _get_custom_date_offset(self, custom_date: date) -> float:
        """
        Get the offset for a custom date.
        Returns offset as a fraction of the year (0.0 to 1.0).
        """
        # Convert date to day of year (0-365)
        start_of_year = date(custom_date.year, 1, 1)
        day_of_year = (custom_date - start_of_year).days
        
        # Convert to fraction of year (0.0 to 1.0)
        return day_of_year / 365.25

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
            'mid_year': 6.0,  # First day of July
            'year_end': 11.0  # First day of December
        }
        return special_map.get(special_name, 0.0)

    def _calculate_peak_offset(self, peak: Union[str, date]) -> float:
        """
        Calculate the offset for a given peak specification.
        For monthly peaks, returns offset for the first day of the month.
        For custom dates, returns offset as fraction of year.
        """
        if isinstance(peak, date):
            return self._get_custom_date_offset(peak)
        elif peak in ['january', 'february', 'march', 'april', 'may', 'june', 
                   'july', 'august', 'september', 'october', 'november', 'december']:
            # Return offset for the first day of the month
            return self._get_month_offset(peak) / 12.0
        elif peak in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']:
            return self._get_day_offset(peak) / 7.0
        elif peak in ['q1', 'q2', 'q3', 'q4']:
            return self._get_quarter_offset(peak) / 4.0
        elif peak in ['year_start', 'mid_year', 'year_end']:
            return self._get_special_offset(peak) / 12.0
        else:
            raise ValueError(f"Unknown peak specification: {peak}")

    def _get_oscillation_frequency(self, peak: Union[str, date]) -> float:
        """
        Get the oscillation frequency based on peak type and date_freq.
        
        Returns:
            Frequency multiplier that determines how many oscillations occur in the time period.
        """
        freq = self.date_freq.lower()
        
        # Custom dates: 1 oscillation per year
        if isinstance(peak, date):
            if 'd' in freq:  # Daily frequency
                return 1.0 / 365.25  # 1 oscillation per year for daily data
            elif 'w' in freq:  # Weekly frequency
                return 1.0 / 52.18   # 1 oscillation per year for weekly data (52.18 weeks per year)
            elif 'm' in freq:  # Monthly frequency
                return 1.0 / 12.0    # 1 oscillation per year for monthly data
            elif 'q' in freq:  # Quarterly frequency
                return 1.0 / 4.0     # 1 oscillation per year for quarterly data
            else:
                return 1.0  # Default to 1 oscillation per year
        
        # Monthly peaks: 1 oscillation per year
        elif peak in ['january', 'february', 'march', 'april', 'may', 'june', 
                   'july', 'august', 'september', 'october', 'november', 'december']:
            if 'd' in freq:  # Daily frequency
                return 1.0 / 365.25  # 1 oscillation per year for daily data
            elif 'w' in freq:  # Weekly frequency
                return 1.0 / 52.18   # 1 oscillation per year for weekly data (52.18 weeks per year)
            elif 'm' in freq:  # Monthly frequency
                return 1.0 / 12.0    # 1 oscillation per year for monthly data
            elif 'q' in freq:  # Quarterly frequency
                return 1.0 / 4.0     # 1 oscillation per year for quarterly data
            else:
                return 1.0  # Default to 1 oscillation per year
        
        # Day-of-week peaks: 1 oscillation per week
        elif peak in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']:
            if 'd' in freq:  # Daily frequency
                return 1.0 / 7.0     # 1 oscillation per week for daily data
            elif 'w' in freq:  # Weekly frequency
                return 1.0           # 1 oscillation per week for weekly data
            elif 'm' in freq:  # Monthly frequency
                return 1.0 / 7.0     # 1 oscillation per week for monthly data
            elif 'q' in freq:  # Quarterly frequency
                return 1.0 / 7.0     # 1 oscillation per week for quarterly data
            else:
                return 1.0 / 7.0     # Default to 1 oscillation per week
        
        # Quarterly peaks: 1 oscillation per quarter
        elif peak in ['q1', 'q2', 'q3', 'q4']:
            if 'd' in freq:  # Daily frequency
                return 1.0 / 91.31   # 1 oscillation per quarter for daily data
            elif 'w' in freq:  # Weekly frequency
                return 1.0 / 13.04   # 1 oscillation per quarter for weekly data
            elif 'm' in freq:  # Monthly frequency
                return 1.0 / 3.0     # 1 oscillation per quarter for monthly data
            elif 'q' in freq:  # Quarterly frequency
                return 1.0           # 1 oscillation per quarter for quarterly data
            else:
                return 1.0 / 4.0     # Default to 1 oscillation per quarter
        
        # Yearly peaks: 1 oscillation per year
        elif peak in ['year_start', 'mid_year', 'year_end']:
            if 'd' in freq:  # Daily frequency
                return 1.0 / 365.25  # 1 oscillation per year for daily data
            elif 'w' in freq:  # Weekly frequency
                return 1.0 / 52.18   # 1 oscillation per year for weekly data
            elif 'm' in freq:  # Monthly frequency
                return 1.0 / 12.0    # 1 oscillation per year for monthly data
            elif 'q' in freq:  # Quarterly frequency
                return 1.0 / 4.0     # 1 oscillation per year for quarterly data
            else:
                return 1.0           # Default to 1 oscillation per year
        
        else:
            return 1.0  # Default frequency

    def build_own_values(self):
        """
        Build seasonality values based on multiple peaks and date frequency.
        
        The logic ensures:
        - Monthly peaks create 1 oscillation per year with peak on the first day of the month
        - Day-of-week peaks create 1 oscillation per week
        - Custom dates create 1 oscillation per year with peak on the specified date
        - Multiple peaks are combined multiplicatively
        """
        values = np.ones(self.num_points)
        
        for peak in self.peaks:
            # Calculate the base offset for this peak
            peak_offset = self._calculate_peak_offset(peak)
            oscillation_freq = self._get_oscillation_frequency(peak)
            
            # Create time array based on the number of points
            t = np.arange(self.num_points)
            
            # Calculate the seasonal pattern
            # Use cosine for monthly peaks and custom dates to ensure peak occurs at the offset point
            # Use sine for day-of-week peaks to maintain existing behavior
            if isinstance(peak, date) or peak in ['january', 'february', 'march', 'april', 'may', 'june', 
                       'july', 'august', 'september', 'october', 'november', 'december']:
                # For monthly peaks and custom dates, use cosine to ensure peak occurs at the specified date
                seasonal_pattern = self.amplitude * np.cos(
                    2 * np.pi * oscillation_freq * t - 
                    2 * np.pi * peak_offset + 
                    self.phase_shift
                ) + 1
            else:
                # For other peaks, use sine to maintain existing behavior
                seasonal_pattern = self.amplitude * np.sin(
                    2 * np.pi * oscillation_freq * t + 
                    2 * np.pi * peak_offset + 
                    self.phase_shift
                ) + 1
            
            # Combine with existing values (multiplicative combination)
            values *= seasonal_pattern
        
        return np.round(values, 3)

    def get_peak_info(self) -> Dict[str, Any]:
        """Get information about the configured peaks."""
        peak_info = {}
        for peak in self.peaks:
            offset = self._calculate_peak_offset(peak)
            frequency = self._get_oscillation_frequency(peak)
            peak_info[str(peak)] = {
                'offset': offset,
                'frequency': frequency,
                'phase': 2 * np.pi * offset + self.phase_shift
            }
        return peak_info

    # def feature_view(self):
    #     """Return a per-point feature indicating configured peaks.

    #     - If peaks contain a single month name, convert it to its month index (0-11).
    #     - Otherwise, return peaks as provided (strings/dates) inside a list.
    #     """
    #     # Single-month conversion case
    #     if len(self.peaks) == 1 and isinstance(self.peaks[0], str) and \
    #        self.peaks[0].lower() in [
    #            'january', 'february', 'march', 'april', 'may', 'june',
    #            'july', 'august', 'september', 'october', 'november', 'december']:
    #         month_idx = self._get_month_offset(self.peaks[0].lower())  # 0-11
    #         rep = month_idx
    #     else:
    #         rep = self.peaks

    #     return np.array([rep] * self.num_points, dtype=object)
