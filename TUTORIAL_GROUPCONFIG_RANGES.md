# Tutorial: Using GroupFactorConfig with Parameter Ranges

This tutorial demonstrates how to use `GroupFactorConfig` with parameter ranges to create diverse datasets with controlled distributions.

## What Changed?

`GroupFactorConfig` now supports parameter ranges, just like `FactorConfig`. This means you can:
- Specify exact parameter values (as before)
- Specify parameter ranges for sampling
- Mix exact values and ranges in the same configuration

## Basic Usage with Ranges

### Example 1: Simple Parameter Ranges

```python
from fakedemand.rowset import RowSet, RowSetConfig, GroupFactorConfig
from fakedemand.factors import Sales, Seasonality, LinearTrend
import datetime as dt

# Create configuration with parameter ranges
config = RowSetConfig(
    groups=[
        GroupFactorConfig(factors={
            Sales: {
                'level': (80, 120),      # Sample from 80-120
                'scale': (15, 25)       # Sample from 15-25
            },
            Seasonality: {
                'peaks': ['july'],
                'amplitude': (0.2, 0.5),  # Sample from 0.2-0.5
                'phase_shift': 0
            },
            LinearTrend: {
                'descend': False,
                'delta': (0.1, 0.4)     # Sample from 0.1-0.4
            }
        })
    ],
    rows_per_group=10,
    random_seed=42,
    date_left=dt.date(2023, 1, 1),
    date_right=dt.date(2023, 12, 31)
)

rowset = RowSet(config)
rowset.generate_groups()

# Each row in the group will have parameters sampled from the ranges
df = rowset.to_dataframe(include_group_info=True)
```

## Types of Parameter Specifications

### 1. Numeric Ranges `(min, max)`

Uniformly samples from the range:

```python
GroupFactorConfig(factors={
    Sales: {
        'level': (80, 120)  # Random value between 80 and 120
    },
    LinearTrend: {
        'delta': (0.1, 0.5)  # Random value between 0.1 and 0.5
    }
})
```

### 2. Discrete Choices `(option1, option2, ...)`

Randomly selects one option:

```python
GroupFactorConfig(factors={
    Seasonality: {
        'peaks': (['july'], ['december'], ['august']),  # Randomly picks one
        'amplitude': 0.3
    },
    LinearTrend: {
        'descend': (True, False),  # Randomly picks True or False
        'delta': 0.2
    }
})
```

### 3. Fixed Values

Uses the exact value (no sampling):

```python
GroupFactorConfig(factors={
    Sales: {
        'level': 100,     # Always 100
        'scale': 20       # Always 20
    }
})
```

## How It Works

When you specify parameter ranges in `GroupFactorConfig`:

1. **Once per group**: Parameters are sampled from the ranges when generating the base configuration
2. **Per-row variations**: Each row within the group gets small variations (±10%) on top of the base parameters
3. **Consistent within group**: All rows in a group will have similar parameters due to the small variations

## Complete Example

```python
from fakedemand.rowset import RowSet, RowSetConfig, GroupFactorConfig
from fakedemand.factors import Sales, Seasonality, LinearTrend
import datetime as dt
import pandas as pd

# Create multiple groups with different parameter distributions
config = RowSetConfig(
    groups=[
        # Group 0: High sales with July seasonality
        GroupFactorConfig(factors={
            Sales: {
                'level': (100, 150),      # High sales range
                'scale': 20
            },
            Seasonality: {
                'peaks': ['july'],
                'amplitude': (0.3, 0.6),  # Strong seasonality
                'phase_shift': 0
            },
            LinearTrend: {
                'descend': False,          # Upward trend
                'delta': (0.2, 0.4)
            }
        }),
        
        # Group 1: Moderate sales with mixed seasonality
        GroupFactorConfig(factors={
            Sales: {
                'level': (60, 100),       # Moderate sales range
                'scale': (15, 25)
            },
            Seasonality: {
                'peaks': (['july'], ['december']),  # Random choice
                'amplitude': (0.15, 0.35),  # Moderate seasonality
                'phase_shift': 0
            },
            LinearTrend: {
                'descend': (True, False),  # Random trend direction
                'delta': (0.1, 0.3)
            }
        }),
        
        # Group 2: Low sales, declining trend
        GroupFactorConfig(factors={
            Sales: {
                'level': (40, 80),        # Low sales range
                'scale': 15
            },
            Seasonality: {
                'peaks': ['march'],
                'amplitude': 0.15,
                'phase_shift': 0
            },
            LinearTrend: {
                'descend': True,          # Declining trend
                'delta': (0.2, 0.4)
            }
        })
    ],
    rows_per_group=15,
    random_seed=42,
    date_left=dt.date(2023, 1, 1),
    date_right=dt.date(2023, 12, 31),
    date_freq='D'
)

# Generate the RowSet
rowset = RowSet(config)
rowset.generate_groups()

# Convert to DataFrame
df = rowset.to_dataframe(include_group_info=True)

# Analyze the results
print("Group Summary:")
for group_id in range(rowset.num_groups):
    group_data = df[df['group_id'] == group_id]
    print(f"\nGroup {group_id}:")
    print(f"  Sales mean: {group_data['sales'].mean():.2f}")
    print(f"  Sales std: {group_data['sales'].std():.2f}")
    print(f"  Rows: {len(group_data)}")
```

## Benefits of Using Ranges

1. **Controlled diversity**: Parameters vary within specified bounds
2. **Natural variation**: Rows within a group are similar but not identical
3. **Flexible configuration**: Mix fixed and ranged parameters
4. **Reproducible**: Same random seed produces same samples

## Parameter Sampling Details

The `_sample_parameter_value` method handles three cases:

1. **Numeric ranges** `(min, max)`:
   - Samples uniformly from the range
   - Preserves integer type if both bounds are integers

2. **Discrete choices** `(option1, option2, ...)`:
   - Randomly selects one option using `random.choice()`

3. **Fixed values**:
   - Uses the value as-is without sampling

## Tips

1. **Use ranges for experiments**: Let the system sample parameters to explore different scenarios
2. **Use fixed values for control**: When you need exact parameters
3. **Mix and match**: Combine ranges and fixed values based on your needs
4. **Set random seeds**: For reproducible experiments
5. **Check your data**: After generation, verify parameter distributions

## Comparison: Old vs New Behavior

### Before (Fixed Parameters)

```python
GroupFactorConfig(factors={
    Sales: {'level': 100, 'scale': 20}  # Always exactly 100 and 20
})
```

### After (With Ranges)

```python
GroupFactorConfig(factors={
    Sales: {
        'level': (80, 120),  # Samples different values per group generation
        'scale': (15, 25)
    }
})
```

## Advanced Example: A/B Testing

```python
from fakedemand.rowset import RowSet, RowSetConfig, GroupFactorConfig
from fakedemand.factors import Sales, Seasonality, LinearTrend, Promo

# Test two strategies: High promotion vs Low promotion
config = RowSetConfig(
    groups=[
        # Strategy A: High promotional activity
        GroupFactorConfig(factors={
            Sales: {'level': 100, 'scale': 20},
            Seasonality: {'peaks': ['july'], 'amplitude': 0.3},
            Promo: {
                'promo_value': (2.0, 3.0),      # High promotional lift
                'num_random_promos': (8, 12)    # Frequent promotions
            }
        }),
        
        # Strategy B: Low promotional activity
        GroupFactorConfig(factors={
            Sales: {'level': 100, 'scale': 20},
            Seasonality: {'peaks': ['july'], 'amplitude': 0.3},
            Promo: {
                'promo_value': (1.2, 1.5),      # Low promotional lift
                'num_random_promos': (2, 4)     # Few promotions
            }
        })
    ],
    rows_per_group=20
)

rowset = RowSet(config)
rowset.generate_groups()

# Compare the two strategies
df = rowset.to_dataframe(include_group_info=True)
print(df.groupby('group_id')['sales'].agg(['mean', 'std']))
```

## Summary

The new parameter range support in `GroupFactorConfig` provides:

- ✅ Same flexibility as `FactorConfig` for parameter ranges
- ✅ Per-group sampling with controlled distributions  
- ✅ Natural variation through small per-row adjustments
- ✅ Mix of exact and ranged parameters
- ✅ Reproducible results with random seeds

Use this feature when you want to define the distribution of parameters for a group rather than fixing exact values.

