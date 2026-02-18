"""
RowSet module for fakedemand.

This module provides functionality to gather several Row objects into a dataset
with randomly sampled groups that have similar properties in terms of factor configurations.
"""

import random
import datetime
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple, Iterator, Union
from dataclasses import dataclass
from collections import defaultdict

from .series import Row
from .factors.seasonality import Seasonality
from .factors.linear_trend import LinearTrend
from .factors.change_points import ChangePoints
from .factors.new_trend import NewTrend
from .factors.sales import Sales
from .factors.constant import Constant, Multiplier
from .factors.promo import Promo
from .factors.noise import Noise


@dataclass
class FactorConfig:
    """Configuration template for a factor with parameter ranges."""
    factor_class: type
    param_ranges: Dict[str, Tuple[Any, Any]]
    weight: float = 1.0  # Probability weight for this factor type


@dataclass
class GroupFactorConfig:
    """Explicit per-group factor configuration.

    The `factors` mapping uses factor classes as keys. Each value is a dict of
    parameters used to construct the factor instance. A special boolean key
    'enabled' may be provided to explicitly enable/disable a factor (defaults
    to True). Presence of a factor key implies it is enabled unless
    'enabled' is set to False.
    
    Parameters can be specified as:
    - Exact values: Use the value directly (e.g., amplitude=0.3)
    - Numeric ranges: Tuple (min, max) for uniform sampling (e.g., amplitude=(0.2, 0.5))
    - Discrete choices: Tuple of options to randomly choose from (e.g., peaks=(['july'], ['december']))
    
    Example:
        GroupFactorConfig(factors={
            Seasonality: {
                'peaks': (['july'], ['december']),  # Random choice
                'amplitude': (0.2, 0.5),  # Sampled from range
                'phase_shift': 0  # Fixed value
            }
        })
    """
    factors: Dict[type, Dict[str, Any]]


@dataclass
class RowSetConfig:
    """Configuration for RowSet initialization that defines groups and their factors."""
    groups: List[GroupFactorConfig]
    rows_per_group: int = 5
    random_seed: Optional[int] = None
    date_left: Optional['datetime.date'] = None
    date_right: Optional['datetime.date'] = None
    date_freq: Optional[str] = None

class RowSet:
    """
    A collection of Row objects organized into groups with similar factor configurations.
    
    This class allows you to create datasets where each group of rows has similar
    factor patterns, making it useful for testing different scenarios or creating
    training datasets with controlled variations.
    """
    
    def __init__(self, 
                 config: Optional[RowSetConfig] = None,
                 rows_per_group: Optional[int] = None,
                 random_seed: Optional[int] = None,
                 date_left: Optional['datetime.date'] = None,
                 date_right: Optional['datetime.date'] = None,
                 date_freq: Optional[str] = None,
                 # Backward compatibility parameters
                 num_groups: Optional[int] = None,
                 **kwargs):
        """
        Initialize a RowSet.
        
        Groups are automatically generated during initialization, so the RowSet
        is ready to use immediately after creation.
        
        Args:
            config: RowSetConfig defining groups and their factor configurations (optional)
            rows_per_group: Override rows_per_group from config (optional)
            random_seed: Override random_seed from config (optional)
            date_left: Override date_left from config (optional)
            date_right: Override date_right from config (optional)
            date_freq: Override date_freq from config (optional)
            num_groups: Number of groups (for backward compatibility, optional)
        """
        # Handle backward compatibility - if config is None but num_groups is provided
        if config is None and num_groups is not None:
            # Create a default config with the specified number of groups
            groups = []
            for i in range(num_groups):
                groups.append(GroupFactorConfig(factors={}))
            
            config = RowSetConfig(
                groups=groups,
                rows_per_group=rows_per_group or 5,
                random_seed=random_seed,
                date_left=date_left,
                date_right=date_right,
                date_freq=date_freq
            )
        elif config is None:
            # Create a default config with 1 group
            config = RowSetConfig(
                groups=[GroupFactorConfig(factors={})],
                rows_per_group=rows_per_group or 5,
                random_seed=random_seed,
                date_left=date_left,
                date_right=date_right,
                date_freq=date_freq
            )
        self.config = config
        self.num_groups = len(config.groups)
        self.rows_per_group = rows_per_group if rows_per_group is not None else config.rows_per_group
        self.total_rows = self.num_groups * self.rows_per_group
        
        # Use config values or override with explicit parameters
        effective_random_seed = random_seed if random_seed is not None else config.random_seed
        effective_date_left = date_left if date_left is not None else config.date_left
        effective_date_right = date_right if date_right is not None else config.date_right
        effective_date_freq = date_freq if date_freq is not None else config.date_freq
        
        if effective_random_seed is not None:
            random.seed(effective_random_seed)
            np.random.seed(effective_random_seed)
        
        self.groups: Dict[int, List[Row]] = {}
        self.group_configs: Dict[int, Dict[str, Any]] = {}
        self.factor_configs: List[FactorConfig] = []
        # Store per-group configs from the main config
        self._per_group_factor_config: Dict[int, GroupFactorConfig] = {}
        for i, group_config in enumerate(config.groups):
            self._per_group_factor_config[i] = group_config

        # Optional global date period for all rows
        self._date_left = effective_date_left
        self._date_right = effective_date_right
        self._date_freq = effective_date_freq
        
        # Initialize with default factor configurations (for backward compatibility)
        self._setup_default_configs()
        
        # Initialize batch sampling state
        self._batch_state = {
            'current_epoch': 0,
            'shuffle_indices': None,
            'batch_seed': effective_random_seed
        }
        
        # Create DataFrame automatically if groups are generated
        self._dataframe = None
        self._has_generated_groups = False
        self._dataframe_has_group_info = False
        
        # Automatically generate groups on initialization
        self.generate_groups()
    
    def _setup_default_configs(self):
        """Set up default factor configurations with reasonable parameter ranges."""
        self.factor_configs = [
            FactorConfig(
                Seasonality,
                {
                    'peaks': (['july'], ['december'], ['saturday'], ['july', 'december']),
                    'amplitude': (0.1, 0.5),
                    'phase_shift': (0, 2 * np.pi)
                },
                weight=0.4
            ),
            FactorConfig(
                LinearTrend,
                {
                    'descend': (True, False),
                    'delta': (0.1, 0.8)
                },
                weight=0.3
            ),
            FactorConfig(
                Promo,
                {
                    'promo_value': (1.5, 3.0),
                    'num_random_promos': (2, 6)
                },
                weight=0.2
            ),
            FactorConfig(
                Noise,
                {
                    'noise_level': (0.05, 0.2),
                    'noise_type': ('normal', 'uniform')
                },
                weight=0.1
            )
        ]
    
    def add_factor_config(self, config: FactorConfig):
        """Add a custom factor configuration."""
        self.factor_configs.append(config)
    
    def generate_groups(self):
        """Generate all groups based on the config-defined group configurations."""
        for group_id in range(self.num_groups):
            # Get the base configuration for this group from config
            base_config = self._generate_base_config(group_id)
            self.group_configs[group_id] = base_config
            
            # Create rows for this group with variations
            group_rows = []
            for row_idx in range(self.rows_per_group):
                row_id = group_id * self.rows_per_group + row_idx
                row = self._create_row_from_config(row_id, base_config)
                group_rows.append(row)
            
            self.groups[group_id] = group_rows
        
        # Automatically create DataFrame after generating groups
        self._has_generated_groups = True
        self._dataframe = self._to_dataframe_internal(include_group_info=False)
    
    def _sample_parameter_value(self, param_range: Any) -> Any:
        """
        Sample a parameter value from a range or option list.
        
        Args:
            param_range: Can be:
                - (min, max) tuple for numeric ranges
                - (option1, option2, ...) tuple for discrete choices
                - Single value to use as-is
                
        Returns:
            Sampled parameter value
        """
        if isinstance(param_range, tuple):
            # Numeric range: sample uniformly
            if isinstance(param_range[0], (int, float)) and len(param_range) == 2:
                value = np.random.uniform(param_range[0], param_range[1])
                # Preserve integer type if both bounds are integers
                if isinstance(param_range[0], int) and isinstance(param_range[1], int):
                    return int(round(value))
                else:
                    return value
            # Discrete choice: randomly select from options
            else:
                return random.choice(param_range)
        else:
            # Single value: use as-is
            return param_range
    
    def _generate_base_config(self, group_id: Optional[int] = None) -> Dict[str, Any]:
        """Generate a base configuration for a group.

        If a `GroupFactorConfig` is set for the given group, it is used to
        explicitly enable/disable factors and supply exact parameters or ranges.
        Otherwise, the default probabilistic selection with `FactorConfig`
        definitions is used.
        """
        config: Dict[str, Dict[str, Any]] = {}

        # If explicit per-group config present, honor it
        if group_id is not None and group_id in self._per_group_factor_config:
            group_cfg = self._per_group_factor_config[group_id]
            for factor_class, params in group_cfg.factors.items():
                enabled = params.get('enabled', True)
                if not enabled:
                    continue
                # Sample parameters from ranges if provided
                sampled_params = {}
                for param_name, param_value in params.items():
                    if param_name == 'enabled':
                        continue  # Skip the 'enabled' control flag
                    # Sample from range or use value as-is
                    sampled_params[param_name] = self._sample_parameter_value(param_value)
                
                config[factor_class.__name__.lower()] = {
                    'class': factor_class,
                    'params': sampled_params
                }
            return config

        # Otherwise, generate stochastically based on global FactorConfig
        selected_factors = self._select_factors_for_group()
        for factor_type, factor_class in selected_factors:
            factor_config = next(fc for fc in self.factor_configs \
                                 if fc.factor_class == factor_class)
            factor_params: Dict[str, Any] = {}
            for param_name, param_range in factor_config.param_ranges.items():
                factor_params[param_name] = self._sample_parameter_value(param_range)
            config[factor_type] = {
                'class': factor_class,
                'params': factor_params
            }
        return config


    def set_group_factor_config(self, group_id: int, 
                                config: Union[GroupFactorConfig, Dict[type, Dict[str, Any]]]):
        """Assign an explicit factor configuration to a group.

        Args:
            group_id: Target group index
            config: Either a `GroupFactorConfig` or a plain dict
                    `{factor_class: {param: value, 'enabled': bool}}`
        """
        if isinstance(config, GroupFactorConfig):
            self._per_group_factor_config[group_id] = config
        else:
            self._per_group_factor_config[group_id] = GroupFactorConfig(factors=config)
    
    def _select_factors_for_group(self) -> List[Tuple[str, type]]:
        """Select which factors to include in a group based on weights."""
        selected = []
        
        for config in self.factor_configs:
            if random.random() < config.weight:
                factor_name = config.factor_class.__name__.lower()
                selected.append((factor_name, config.factor_class))
        
        # Ensure at least one factor is selected
        if not selected:
            # Fallback to seasonality if nothing selected
            seasonality_config = next(fc for fc in self.factor_configs 
                                    if fc.factor_class == Seasonality)
            selected.append(('seasonality', Seasonality))
        
        return selected
    
    def _create_row_from_config(self, row_id: int, base_config: Dict[str, Any]) -> Row:
        """Create a Row object from a group configuration with small variations.
        
        For discrete choice parameters (tuples of options), samples per-row.
        For numeric parameters, adds small variations to the base config.
        """
        factors = []
        
        # Get the original group config to check for discrete choices
        group_id = row_id // self.rows_per_group
        group_cfg = None
        if group_id in self._per_group_factor_config:
            group_cfg = self._per_group_factor_config[group_id]
        
        # Create all factors from configuration
        for factor_name, factor_info in base_config.items():
            factor_class = factor_info['class']
            base_params = factor_info['params'].copy()
            
            # Check if we have discrete choices in the original config
            if group_cfg and factor_class in group_cfg.factors:
                original_params = group_cfg.factors[factor_class]
                
                # Re-sample discrete choices per-row
                for param_name, param_value in original_params.items():
                    if param_name == 'enabled':
                        continue
                    # If it's a discrete choice (tuple of options)
                    if isinstance(param_value, tuple):
                        # Check if it's a discrete choice (tuple with multiple options, not a numeric range)
                        # Numeric ranges are 2-element tuples of numbers
                        # Discrete choices are tuples of non-numeric types or tuples with >2 elements
                        # We check the types of elements, handling the case where Python treats bool as int
                        first_elem_is_numeric = isinstance(param_value[0], (int, float, bool)) and \
                                                  not isinstance(param_value[0], bool)
                        
                        is_discrete_choice = (
                            len(param_value) != 2 or 
                            not (first_elem_is_numeric and len(param_value) == 2)
                        )
                        
                        if is_discrete_choice:
                            # Re-sample discrete choice for this row
                            sampled_value = self._sample_parameter_value(param_value)
                            base_params[param_name] = sampled_value
                        elif param_name not in base_params:
                            # Numeric range - sample if not already in base_params
                            sampled_value = self._sample_parameter_value(param_value)
                            base_params[param_name] = sampled_value
            
            # Add small variations to numeric parameters
            varied_params = self._add_parameter_variations(base_params)
            
            # Create factor instance
            try:
                factor = factor_class(**varied_params)
                factors.append(factor)
            except Exception as e:
                # Fallback to default parameters if variation fails
                try:
                    factor = factor_class(**base_params)
                    factors.append(factor)
                except Exception as e2:
                    print(f"Warning: Could not create {factor_name} factor: {e2}")
                    continue
        
        # Create the row - Row.activate_factors will handle the dependencies
        row = Row(
            idx=row_id,
            factors=factors,
            date_left=self._date_left,
            date_right=self._date_right,
            date_freq=self._date_freq
        )
        return row
    
    def _add_parameter_variations(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Add small random variations to parameters."""
        varied_params = params.copy()
        
        for param_name, param_value in varied_params.items():
            if isinstance(param_value, (int, float)):
                # Add ±10% variation for numeric parameters
                variation = param_value * 0.1
                new_value = param_value + np.random.uniform(-variation, variation)
                
                # Preserve integer type for parameters that should be integers
                if isinstance(param_value, int):
                    varied_params[param_name] = int(round(new_value))
                else:
                    varied_params[param_name] = new_value
            elif isinstance(param_value, list):
                # For list parameters, keep the same but maybe shuffle
                if random.random() < 0.3:  # 30% chance to shuffle
                    varied_params[param_name] = param_value.copy()
                    random.shuffle(varied_params[param_name])
        
        return varied_params
    
    def get_all_rows(self) -> List[Row]:
        """Get all rows from all groups as a flat list."""
        all_rows = []
        for group_rows in self.groups.values():
            all_rows.extend(group_rows)
        return all_rows
    
    def get_group_rows(self, group_id: int) -> List[Row]:
        """Get rows from a specific group."""
        return self.groups.get(group_id, [])
    
    def get_group_config(self, group_id: int) -> Dict[str, Any]:
        """Get the configuration for a specific group."""
        return self.group_configs.get(group_id, {})
    
    @property
    def dataframe(self) -> Optional[pd.DataFrame]:
        """Get the cached DataFrame. Returns None if groups haven't been generated yet."""
        return self._dataframe
    
    def to_dataframe(self, include_group_info: bool = False) -> pd.DataFrame:
        """Convert all rows to a single pandas DataFrame."""
        # Return cached DataFrame if available and include_group_info matches
        if self._dataframe is not None and self._dataframe_has_group_info == include_group_info:
            return self._dataframe
        
        # Build the dataframe
        df = self._to_dataframe_internal(include_group_info)
        
        # Cache it if it matches the default
        if include_group_info == False:
            self._dataframe = df
            self._dataframe_has_group_info = False
        
        return df
    
    def _to_dataframe_internal(self, include_group_info: bool = False) -> pd.DataFrame:
        """Internal method to build the DataFrame."""
        
        all_dfs = []
        
        for group_id, group_rows in self.groups.items():
            for row in group_rows:
                # Ensure the row has processed data and dependencies are applied
                # This is crucial for getting the properly scaled sales values
                row.get_pandas_df()
                
                # Start with required columns
                df_data = {
                    'date': list(row.date_range),
                    'id': row.idx
                }
                
                if include_group_info:
                    df_data['group_id'] = group_id
                    df_data['group_config'] = str(self.group_configs[group_id])
                
                # Process each factor
                for factor in row.factors:    
                    try:
                        if hasattr(factor, 'feature_view') and callable(factor.feature_view):
                            feature_values = factor.feature_view()
                            if feature_values is not None and len(feature_values) > 0:
                                # Handle 2D arrays by converting to string representation
                                if hasattr(feature_values, 'shape') and len(feature_values.shape) > 1:
                                    # Convert 2D array to list of strings
                                    feature_values = [str(val) for val in feature_values]
                                df_data[factor.name] = feature_values
                    except NotImplementedError:
                        # Skip factors that don't implement feature_view
                        continue
                    except Exception as e:
                        # Skip factors that fail for other reasons
                        continue
                    
                # Create DataFrame for this row
                df = pd.DataFrame(df_data)
                all_dfs.append(df)
        
        if all_dfs:
            df = pd.concat(all_dfs, ignore_index=True)
            return df
        else:
            return pd.DataFrame()
    
    def get_group_summary(self) -> pd.DataFrame:
        """Get a summary of all groups and their configurations."""
        summary_data = []
        
        for group_id in range(self.num_groups):
            config = self.group_configs.get(group_id, {})
            row_count = len(self.groups.get(group_id, []))
            
            # Extract factor information
            factors_info = []
            for factor_name, factor_info in config.items():
                factor_class = factor_info['class'].__name__
                params_str = str(factor_info['params'])
                factors_info.append(f"{factor_class}: {params_str}")
            
            summary_data.append({
                'group_id': group_id,
                'num_rows': row_count,
                'factors': '; '.join(factors_info),
                'config': str(config)
            })
        
        return pd.DataFrame(summary_data)
    
    def render_group(self, group_id: int, column: str = 'sales', show_promo_points=True):
        """Render all rows in a specific group."""
        group_rows = self.get_group_rows(group_id)
        if not group_rows:
            print(f"No rows found in group {group_id}")
            return
        
        for row in group_rows:
            row.render_pandas_df(column, show_promo_points=show_promo_points)
    
    def render_all_groups(self, column: str = 'sales', show_promo_points=True):
        """Render all groups."""
        for group_id in range(self.num_groups):
            self.render_group(group_id, column, show_promo_points=show_promo_points)
    
    def render(self, column: str = 'sales', max_groups_to_render: int = 10):
        """Render 2 random examples from each group.
        
        Args:
            column: Column name to render (default 'sales')
            max_groups_to_render: Maximum number of groups to render (default 10)
                If number of groups exceeds this, no visualization is shown
        """
        if not self.groups:
            print("No groups found. This should not happen as groups are generated automatically during initialization.")
            return
        
        if self.num_groups > max_groups_to_render:
            print(f"Too many groups ({self.num_groups}) to render. Skipping visualization.")
            print(f"Use max_groups_to_render parameter to override this limit (current: {max_groups_to_render})")
            return
        
        print(f"Rendering 2 random examples from each of {self.num_groups} groups...")
        
        for group_id in range(self.num_groups):
            group_rows = self.get_group_rows(group_id)
            if not group_rows:
                print(f"No rows found in group {group_id}")
                continue
            
            # Get group configuration for title
            group_config = self.get_group_config(group_id)
            
            # Create a descriptive title with factor names and key parameters
            factor_descriptions = []
            for factor_name, factor_info in group_config.items():
                factor_class = factor_info['class'].__name__
                params = factor_info.get('params', {})
                
                # Create a compact description of key parameters
                param_strs = []
                for param_key, param_value in params.items():
                    # Format parameter values nicely
                    if isinstance(param_value, float):
                        param_strs.append(f"{param_key}={param_value:.2f}")
                    elif isinstance(param_value, list):
                        param_strs.append(f"{param_key}={param_value}")
                    else:
                        param_strs.append(f"{param_key}={param_value}")
                
                if param_strs:
                    factor_desc = f"{factor_class}({', '.join(param_strs)})"
                else:
                    factor_desc = factor_class
                factor_descriptions.append(factor_desc)
            
            group_title = f"Group {group_id} ({', '.join(factor_descriptions)})"
            
            # Select 2 random rows from this group
            selected_rows = random.sample(group_rows, min(2, len(group_rows)))
            
            print(f"\n{group_title} - showing {len(selected_rows)} random examples:")
            for idx, row in enumerate(selected_rows):
                row_title = f"{group_title} - Example {idx+1}"
                row.render_pandas_df(column, title=row_title, show_promo_points=True)
    
    def save_to_csv(self, filepath: str, include_group_info: bool = True):
        """Save the dataset to a CSV file."""
        df = self.to_dataframe(include_group_info)
        df.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistical information about the dataset."""
        stats = {
            'total_rows': self.total_rows,
            'num_groups': self.num_groups,
            'rows_per_group': self.rows_per_group,
            'group_sizes': {gid: len(rows) for gid, rows in self.groups.items()},
            'factor_distribution': self._get_factor_distribution()
        }
        return stats
    
    def _get_factor_distribution(self) -> Dict[str, int]:
        """Get distribution of factors across all groups."""
        factor_counts = defaultdict(int)
        
        for config in self.group_configs.values():
            for factor_name in config.keys():
                factor_counts[factor_name] += 1
        
        return dict(factor_counts)

    def create_batch_sampler(self, 
                            batch_size: int,
                            shuffle: bool = True,
                            drop_last: bool = False,
                            random_seed: Optional[int] = None) -> 'BatchSampler':
        """
        Create a batch sampler for neural network training.
        
        Args:
            batch_size: Size of each batch
            shuffle: Whether to shuffle data between epochs
            drop_last: Whether to drop the last incomplete batch
            random_seed: Random seed for reproducible shuffling
            
        Returns:
            BatchSampler instance for iterating over batches
        """
        return BatchSampler(
            rowset=self,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            random_seed=random_seed
        )
    
    def get_batch(self, 
                  batch_size: int,
                  batch_idx: int,
                  shuffle: bool = True,
                  random_seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get a single batch of data for training.
        
        Args:
            batch_size: Size of the batch (number of rows)
            batch_idx: Index of the batch to retrieve
            shuffle: Whether to shuffle data (only affects first call)
            random_seed: Random seed for reproducible shuffling
            
        Returns:
            Tuple of (features, targets) as numpy arrays
        """
        # Get all rows (not the full DataFrame with time series)
        all_rows = self.get_all_rows()
        
        if not all_rows:
            raise ValueError("No data available for batching")
        
        # Calculate batch boundaries
        total_samples = len(all_rows)
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total_samples)
        
        if start_idx >= total_samples:
            raise IndexError(f"Batch index {batch_idx} is out of range")
        
        # Apply shuffling if requested
        if shuffle and random_seed is not None:
            # Create a local random state for this call
            local_rng = np.random.RandomState(random_seed)
            shuffle_indices = local_rng.permutation(total_samples)
            # Apply shuffle to row indices
            batch_indices = shuffle_indices[start_idx:end_idx]
        else:
            batch_indices = list(range(start_idx, end_idx))
        
        # Extract batch rows
        batch_rows = [all_rows[i] for i in batch_indices]
        
        # Convert to features and targets
        features, targets = self._rows_to_features_targets(batch_rows)
        
        return features, targets
    
    def get_stratified_batch(self, 
                            batch_size: int,
                            batch_idx: int,
                            shuffle: bool = True,
                            random_seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get a stratified batch ensuring representation from all groups.
        
        Args:
            batch_size: Size of the batch (number of rows)
            batch_idx: Index of the batch to retrieve
            shuffle: Whether to shuffle within groups
            random_seed: Random seed for reproducible shuffling
            
        Returns:
            Tuple of (features, targets) as numpy arrays
        """
        # Calculate samples per group for this batch
        samples_per_group = max(1, batch_size // self.num_groups)
        remaining_samples = batch_size % self.num_groups
        
        batch_rows = []
        
        # Create local random state for shuffling
        local_rng = np.random.RandomState(random_seed) if random_seed is not None else np.random
        
        # Sample from each group
        for group_id in range(self.num_groups):
            group_rows = self.get_group_rows(group_id)
            
            if not group_rows:
                continue
            
            # Determine how many samples to take from this group
            if group_id < remaining_samples:
                group_batch_size = samples_per_group + 1
            else:
                group_batch_size = samples_per_group
            
            # Calculate offset for this batch to avoid taking the same samples
            total_group_samples = len(group_rows)
            offset = (batch_idx * group_batch_size) % total_group_samples
            
            # Shuffle within group if requested
            if shuffle:
                # Use a different seed for each group to ensure variety
                group_seed = random_seed + group_id if random_seed is not None else None
                group_rng = np.random.RandomState(group_seed) if group_seed is not None else np.random
                # Shuffle the row indices
                row_indices = list(range(total_group_samples))
                group_rng.shuffle(row_indices)
                # Apply offset and take samples
                start_idx = offset
                end_idx = min(start_idx + group_batch_size, total_group_samples)
                
                if end_idx > total_group_samples:
                    # Handle wrap-around
                    first_indices = row_indices[start_idx:total_group_samples]
                    second_indices = row_indices[:(end_idx - total_group_samples)]
                    selected_indices = first_indices + second_indices
                else:
                    selected_indices = row_indices[start_idx:end_idx]
            else:
                # No shuffling, just take sequential samples with offset
                start_idx = offset
                end_idx = min(start_idx + group_batch_size, total_group_samples)
                
                if end_idx > total_group_samples:
                    # Handle wrap-around
                    first_indices = list(range(start_idx, total_group_samples))
                    second_indices = list(range(end_idx - total_group_samples))
                    selected_indices = first_indices + second_indices
                else:
                    selected_indices = list(range(start_idx, end_idx))
            
            # Take samples from this group
            group_samples = min(group_batch_size, total_group_samples)
            selected_rows = [group_rows[i] for i in selected_indices[:group_samples]]
            batch_rows.extend(selected_rows)
        
        # Convert to features and targets
        if batch_rows:
            features, targets = self._rows_to_features_targets(batch_rows)
            
            # Ensure we don't exceed the requested batch size
            if len(features) > batch_size:
                features = features[:batch_size]
                targets = targets[:batch_size]
            
            return features, targets
        else:
            raise ValueError("No data available from any group")
    
    def _rows_to_features_targets(self, rows: List['Row']) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert a list of Row objects to features and targets arrays.
        
        Args:
            rows: List of Row objects
            
        Returns:
            Tuple of (features, targets) as numpy arrays
        """
        features_list = []
        targets_list = []
        
        # Process each row to ensure sales column is available
        for row in rows:
            # Create the same data structure as to_dataframe method
            df_data = {
                'date': list(row.date_range),
                'id': row.idx
            }
            
            # Process each factor to populate the data
            for factor in row.factors:
                # All factors are processed the same way
                try:
                    if hasattr(factor, 'feature_view') and callable(factor.feature_view):
                        feature_values = factor.feature_view()
                        if feature_values is not None and len(feature_values) > 0:
                            # Handle 2D arrays by converting to string representation
                            if hasattr(feature_values, 'shape') and len(feature_values.shape) > 1:
                                # Convert 2D array to list of strings
                                feature_values = [str(val) for val in feature_values]
                            # Use factor name as column name
                            df_data[factor.name] = feature_values
                except NotImplementedError:
                    # Skip factors that don't implement feature_view
                    continue
                except Exception as e:
                    # Skip factors that fail for other reasons
                    continue
            
            # Check if sales column was populated (if Sales factor is present)
            if 'sales' not in df_data:
                continue
            
            # Extract features (all columns except date, id, and sales)
            feature_cols = [col for col in df_data.keys() if col not in ['date', 'id', 'sales']]
            feature_names = sorted(feature_cols)
            
            # Extract features with consistent ordering
            row_features = []
            for feature_name in feature_names:
                if feature_name in df_data:
                    feature_values = df_data[feature_name]
                    if isinstance(feature_values, np.ndarray):
                        row_features.append(feature_values)
                    else:
                        # Convert to numpy array if needed
                        row_features.append(np.array(feature_values))
                else:
                    # If feature is missing, fill with zeros
                    row_features.append(np.zeros(len(df_data['sales'])))
            
            # Extract targets
            row_targets = df_data['sales']
            
            # Convert to numpy arrays
            # Even if no features, we still want the targets
            if row_features:
                row_features_array = np.column_stack(row_features)
            else:
                # If no features, create a dummy feature array (all zeros)
                row_features_array = np.zeros((len(row_targets), 1))
            
            features_list.append(row_features_array)
            targets_list.append(row_targets)
        
        if not features_list:
            raise ValueError("No valid data found in rows")
        
        # Concatenate all rows
        features = np.vstack(features_list)
        targets = np.hstack(targets_list)
        
        return features, targets


class BatchSampler:
    """
    A batch sampler for neural network training with RowSet data.
    
    This class provides consistent, reproducible batch sampling with options
    for shuffling and stratified sampling by groups.
    """
    
    def __init__(self, 
                 rowset: RowSet,
                 batch_size: int,
                 shuffle: bool = True,
                 drop_last: bool = False,
                 random_seed: Optional[int] = None):
        """
        Initialize the batch sampler.
        
        Args:
            rowset: The RowSet instance to sample from
            batch_size: Size of each batch
            shuffle: Whether to shuffle data between epochs
            drop_last: Whether to drop the last incomplete batch
            random_seed: Random seed for reproducible shuffling
        """
        self.rowset = rowset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.random_seed = random_seed
        
        # Calculate number of batches
        self.total_samples = rowset.total_rows
        self.num_batches = self.total_samples // batch_size
        
        if not drop_last and self.total_samples % batch_size != 0:
            self.num_batches += 1
        
        # Initialize epoch state
        self.current_epoch = 0
        self._shuffle_indices = None
        
        # Set random seed if provided
        if random_seed is not None:
            np.random.seed(random_seed)
    
    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return self.num_batches
    
    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Iterate over batches for one epoch."""
        return self._get_batch_iterator()
    
    def _get_batch_iterator(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Get iterator for batches in current epoch."""
        # Update shuffle indices if shuffling is enabled
        if self.shuffle:
            self._update_shuffle_indices()
        
        # Iterate over batches
        for batch_idx in range(self.num_batches):
            if self.shuffle and self._shuffle_indices is not None:
                # Use shuffled indices for this batch
                batch_data = self._get_batch_with_shuffle(batch_idx)
            else:
                # Use regular batch sampling
                batch_data = self.rowset.get_batch(
                    batch_size=self.batch_size,
                    batch_idx=batch_idx,
                    shuffle=False,
                    random_seed=None
                )
            
            yield batch_data
        
        # Increment epoch counter
        self.current_epoch += 1
    
    def _update_shuffle_indices(self):
        """Update shuffle indices for the current epoch."""
        if self.random_seed is not None:
            # Use epoch-specific seed for consistent shuffling
            epoch_seed = self.random_seed + self.current_epoch
            local_rng = np.random.RandomState(epoch_seed)
        else:
            local_rng = np.random
        
        self._shuffle_indices = local_rng.permutation(self.total_samples)
    
    def _get_batch_with_shuffle(self, batch_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get a batch using pre-computed shuffle indices."""
        # Get all rows
        all_rows = self.rowset.get_all_rows()
        
        if not all_rows:
            raise ValueError("No data available for batching")
        
        # Calculate batch boundaries
        start_idx = batch_idx * self.batch_size
        end_idx = min(start_idx + self.batch_size, self.total_samples)
        
        # Extract batch rows using shuffle indices
        batch_indices = self._shuffle_indices[start_idx:end_idx]
        batch_rows = [all_rows[i] for i in batch_indices]
        
        # Convert to features and targets
        features, targets = self.rowset._rows_to_features_targets(batch_rows)
        
        return features, targets
    
    def get_stratified_batch(self, batch_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get a stratified batch ensuring representation from all groups.
        
        Args:
            batch_idx: Index of the batch to retrieve
            
        Returns:
            Tuple of (features, targets) as numpy arrays
        """
        return self.rowset.get_stratified_batch(
            batch_size=self.batch_size,
            batch_idx=batch_idx,
            shuffle=self.shuffle,
            random_seed=self.random_seed
        )
    
    def get_batch(self, 
                  batch_size: int,
                  batch_idx: int,
                  shuffle: bool = True,
                  random_seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get a single batch of data for training.
        
        Args:
            batch_size: Size of the batch
            batch_idx: Index of the batch to retrieve
            shuffle: Whether to shuffle data (only affects first call)
            random_seed: Random seed for reproducible shuffling
            
        Returns:
            Tuple of (features, targets) as numpy arrays
        """
        # If using the sampler's batch size and shuffle settings, use internal method
        if batch_size == self.batch_size and shuffle == self.shuffle:
            if self.shuffle and self._shuffle_indices is not None:
                return self._get_batch_with_shuffle(batch_idx)
            else:
                return self.rowset.get_batch(
                    batch_size=batch_size,
                    batch_idx=batch_idx,
                    shuffle=False,
                    random_seed=None
                )
        else:
            # Use the rowset method with custom parameters
            return self.rowset.get_batch(
                batch_size=batch_size,
                batch_idx=batch_idx,
                shuffle=shuffle,
                random_seed=random_seed
            )
    
    def reset_epoch(self):
        """Reset the epoch counter and shuffle indices."""
        self.current_epoch = 0
        self._shuffle_indices = None
    
    def set_random_seed(self, seed: int):
        """Update the random seed for reproducible results."""
        self.random_seed = seed
        np.random.seed(seed)
        self._shuffle_indices = None


def create_sample_rowset(num_groups: int = 3, 
                        rows_per_group: int = 5,
                        random_seed: Optional[int] = None) -> RowSet:
    """
    Create a sample RowSet with predefined configurations.
    
    This is a convenience function to quickly create a RowSet with
    reasonable default configurations for testing and demonstration.
    """
    # Create default group configs
    groups = []
    for i in range(num_groups):
        groups.append(GroupFactorConfig(factors={
            Seasonality: {'peaks': ['july'], 'amplitude': 0.3},
            LinearTrend: {'descend': False, 'delta': 0.5},
            Promo: {'promo_value': 1.5, 'num_random_promos': 3},
            Noise: {'noise_level': 0.1, 'noise_type': 'normal'},
            Sales: {'level': 100, 'scale': 20}
        }))
    
    config = RowSetConfig(
        groups=groups,
        rows_per_group=rows_per_group,
        random_seed=random_seed
    )
    
    rowset = RowSet(config)
    return rowset


if __name__ == "__main__":
    # Example usage
    print("Creating a sample RowSet...")
    rowset = create_sample_rowset(num_groups=2, rows_per_group=3, random_seed=42)
    
    print(f"Created RowSet with {rowset.total_rows} total rows")
    print("\nGroup summary:")
    print(rowset.get_group_summary())
    
    print("\nDataset statistics:")
    print(rowset.get_statistics())
    
    # Convert to DataFrame (automatically created during RowSet initialization)
    df = rowset.to_dataframe()
    print(f"\nDataFrame shape: {df.shape}")
    print(f"DataFrame columns: {df.columns.tolist()}")
    
    # Access the DataFrame via the property
    print(f"\nDataFrame accessed via property: {rowset.dataframe is not None}")
    
    # Demonstrate the new render() method
    # This will show 2 random examples from each group
    # Uncomment to run: rowset.render()
