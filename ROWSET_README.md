# RowSet Module Documentation

The `RowSet` module provides functionality to gather several `Row` objects into a dataset with randomly sampled groups that have similar properties in terms of factor configurations.

## Overview

The `RowSet` class allows you to create datasets where each group of rows has similar factor patterns, making it useful for:
- Testing different scenarios with controlled variations
- Creating training datasets with consistent patterns
- Generating synthetic data for machine learning experiments
- Comparing the effects of different factor combinations

## Key Features

- **Grouped Organization**: Organize rows into groups with similar factor configurations
- **Automatic Generation**: Automatically generate groups with configurable parameters
- **Parameter Variations**: Add controlled variations within groups while maintaining similarity
- **Flexible Configuration**: Customize factor types, parameter ranges, and selection weights
- **Data Export**: Convert to pandas DataFrames and export to CSV
- **Visualization**: Built-in plotting and rendering capabilities
- **Statistics**: Comprehensive dataset statistics and group summaries

## Basic Usage

### Creating a Simple RowSet

```python
from fakedemand import RowSet

# Create a RowSet with 3 groups, 5 rows per group
rowset = RowSet(num_groups=3, rows_per_group=5, random_seed=42)

# Generate the groups
rowset.generate_groups()

# Access all rows
all_rows = rowset.get_all_rows()
print(f"Total rows: {len(all_rows)}")

# Get group information
summary = rowset.get_group_summary()
print(summary)
```

### Working with Groups

```python
# Get rows from a specific group
group_0_rows = rowset.get_group_rows(0)

# Get configuration for a group
group_config = rowset.get_group_config(0)
print(f"Group 0 uses factors: {list(group_config.keys())}")

# Render a specific group
rowset.render_group(0, column='sales')
```

### Exporting Data

```python
# Convert to pandas DataFrame
df = rowset.to_dataframe(include_group_info=True)
print(f"DataFrame shape: {df.shape}")

# Save to CSV
rowset.save_to_csv("dataset.csv")
```

## Advanced Configuration

### Custom Factor Configurations

```python
from fakedemand import FactorConfig
from fakedemand.factors import Seasonality, Sales, Promo

# Create custom factor configurations
custom_configs = [
    FactorConfig(
        Seasonality,
        {
            'peaks': (['july'], ['december'], ['saturday']),
            'amplitude': (0.2, 0.6),
            'phase_shift': (0, np.pi)
        },
        weight=0.6  # 60% chance of being selected
    ),
    FactorConfig(
        Sales,
        {
            'level': (100, 300),
            'scale': (20, 80)
        },
        weight=0.4
    )
]

# Create RowSet and add custom configs
rowset = RowSet(num_groups=2, rows_per_group=4)
for config in custom_configs:
    rowset.add_factor_config(config)

rowset.generate_groups()
```

### Parameter Ranges

The `param_ranges` in `FactorConfig` and parameters in `GroupFactorConfig` can be specified in several ways:

1. **Numeric Range**: `(min_value, max_value)` - generates random values in the range
2. **List of Options**: `(option1, option2, option3)` - randomly selects from options
3. **Single Value**: `value` - uses the exact value

#### Using FactorConfig with Ranges
```python
FactorConfig(
    Seasonality,
    {
        'peaks': (['july'], ['december']),  # List of options
        'amplitude': (0.1, 0.5),           # Numeric range
        'phase_shift': 0                   # Single value
    }
)
```

#### Using GroupFactorConfig with Ranges

You can now use parameter ranges directly in `GroupFactorConfig` to sample parameters for each group:

```python
from fakedemand.rowset import RowSetConfig, GroupFactorConfig
from fakedemand.factors import Seasonality, LinearTrend, Sales

config = RowSetConfig(
    groups=[
        GroupFactorConfig(factors={
            Sales: {
                'level': (80, 120),      # Sample level from range
                'scale': 20              # Fixed value
            },
            Seasonality: {
                'peaks': (['july'], ['december']),  # Random choice
                'amplitude': (0.2, 0.5),            # Sample from range
                'phase_shift': 0                     # Fixed value
            },
            LinearTrend: {
                'descend': (True, False),  # Random boolean choice
                'delta': (0.1, 0.4)       # Sample from range
            }
        })
    ],
    rows_per_group=10
)
```

This allows each group to have its parameters sampled from distributions, creating controlled diversity within groups while allowing natural variation between groups.

## Default Factor Configurations

The RowSet comes with sensible default configurations for common factors:

- **Seasonality**: Various peak combinations with configurable amplitudes
- **LinearTrend**: Trend direction and magnitude variations
- **Sales**: Different sales levels and scales
- **Promo**: Promotional value and frequency variations

## Parameter Variations

Each group maintains similar factor configurations, but individual rows within a group have small parameter variations:

- **Numeric parameters**: ±10% variation
- **Integer parameters**: Preserved as integers with rounding
- **List parameters**: Occasional shuffling for variety

## Example Use Cases

### 1. A/B Testing Scenarios

```python
# Create two groups with different seasonality patterns
rowset = RowSet(num_groups=2, rows_per_group=10)

# Group 0: Summer-focused seasonality
summer_config = FactorConfig(
    Seasonality,
    {'peaks': (['july', 'august'],), 'amplitude': (0.3, 0.5)},
    weight=1.0
)

# Group 1: Winter-focused seasonality  
winter_config = FactorConfig(
    Seasonality,
    {'peaks': (['december', 'january'],), 'amplitude': (0.3, 0.5)},
    weight=1.0
)

rowset.add_factor_config(summer_config)
rowset.add_factor_config(winter_config)
rowset.generate_groups()
```

### 2. Machine Learning Training Data

```python
# Create diverse training data with controlled patterns
rowset = RowSet(num_groups=5, rows_per_group=20, random_seed=123)

# Generate training dataset
rowset.generate_groups()

# Export for ML training
df = rowset.to_dataframe(include_group_info=True)
df.to_csv("training_data.csv", index=False)
```

### 3. Performance Testing

```python
# Test system performance with different data patterns
rowset = RowSet(num_groups=10, rows_per_group=100)

# Generate large dataset
rowset.generate_groups()

# Measure processing time for different groups
import time
for group_id in range(10):
    start_time = time.time()
    group_rows = rowset.get_group_rows(group_id)
    # Process group...
    end_time = time.time()
    print(f"Group {group_id}: {end_time - start_time:.3f}s")
```

## API Reference

### RowSet Class

#### Constructor
```python
RowSet(num_groups=3, rows_per_group=5, random_seed=None)
```

#### Methods

- `generate_groups()`: Generate all groups with similar configurations
- `add_factor_config(config)`: Add a custom factor configuration
- `get_all_rows()`: Get all rows from all groups
- `get_group_rows(group_id)`: Get rows from a specific group
- `get_group_config(group_id)`: Get configuration for a specific group
- `to_dataframe(include_group_info=True)`: Convert to pandas DataFrame
- `get_group_summary()`: Get summary of all groups
- `render_group(group_id, column='sales')`: Render a specific group
- `render_all_groups(column='sales')`: Render all groups
- `save_to_csv(filepath, include_group_info=True)`: Save to CSV file
- `get_statistics()`: Get comprehensive dataset statistics

### FactorConfig Class

```python
@dataclass
class FactorConfig:
    factor_class: type           # The factor class to use
    param_ranges: Dict[str, Tuple[Any, Any]]  # Parameter ranges
    weight: float = 1.0         # Selection probability weight
```

## Best Practices

1. **Use meaningful random seeds** for reproducible results
2. **Balance factor weights** to control which factors appear more frequently
3. **Test parameter ranges** to ensure they work with your factors
4. **Monitor group sizes** for balanced datasets
5. **Use group information** for analysis and debugging

## Troubleshooting

### Common Issues

1. **Factor creation warnings**: Check parameter types and ranges
2. **Empty groups**: Verify factor configurations and weights
3. **Import errors**: Ensure all required factors are available

### Debugging

```python
# Check group configurations
for group_id in range(rowset.num_groups):
    config = rowset.get_group_config(group_id)
    print(f"Group {group_id}: {config}")

# Verify factor parameters
for row in rowset.get_all_rows():
    for factor in row.factors:
        print(f"Row {row.idx}, {factor.__class__.__name__}: {factor.__dict__}")
```

## Performance Considerations

- **Memory usage**: Large datasets can consume significant memory
- **Generation time**: Complex factor configurations increase generation time
- **Rendering**: Plotting many rows can be slow; consider sampling for visualization

## Future Enhancements

Potential improvements for future versions:
- Support for more complex factor dependencies
- Advanced parameter correlation controls
- Integration with external data sources
- Enhanced visualization options
- Performance optimizations for large datasets
