# Promo Factor Documentation

The `Promo` factor is a new addition to the fakedemand package that creates promotional periods with elevated values during promo periods and baseline values (1.0) during non-promo periods.

## Overview

The Promo factor follows the same interface pattern as other factors in the fakedemand package and can be used in combination with other factors like Seasonality, LinearTrend, etc.

## Basic Usage

### Import the Promo Factor

```python
from fakedemand.factors.promo import Promo
```

### Create a Promo Factor with Random Promotional Periods

```python
# Basic usage with default parameters
promo = Promo()

# Customize the promotional value and number of random promos
promo = Promo(
    promo_value=2.5,           # Value during promo periods
    num_random_promos=4,       # Number of promo periods to generate
    min_promo_length=3,        # Minimum length of each promo period
    max_promo_length=6,        # Maximum length of each promo period
    random_seed=42             # For reproducible results
)
```

### Create a Promo Factor with Specific Promotional Periods

```python
from datetime import date

# Define specific promotional periods
promo_periods = [
    (date(2022, 3, 15), date(2022, 3, 20)),  # March 15-20
    (date(2022, 7, 1), date(2022, 7, 7)),    # July 1-7
    date(2022, 12, 25),                       # Christmas (single day)
]

promo = Promo(
    promo_value=3.0,
    promo_periods=promo_periods
)
```

## Parameters

### Constructor Parameters

- **`promo_value`** (float, default: 2.0): The value to use during promotional periods
- **`promo_periods`** (List[Union[tuple, date]], default: None): List of promotional periods
  - Can be `(start_date, end_date)` tuples for date ranges
  - Can be single `date` objects for single-day promos
  - If `None`, random promotional periods will be generated
- **`num_random_promos`** (int, default: 3): Number of random promotional periods to generate
- **`min_promo_length`** (int, default: 2): Minimum length of random promo periods
- **`max_promo_length`** (int, default: 5): Maximum length of random promo periods
- **`random_seed`** (int, optional): Random seed for reproducible random promo generation

### Promotional Period Formats

1. **Date Range**: `(start_date, end_date)` tuple
   ```python
   (date(2022, 6, 1), date(2022, 6, 30))  # All of June
   ```

2. **Single Date**: Single `date` object
   ```python
   date(2022, 12, 25)  # Christmas Day
   ```

3. **Mixed List**: Combination of both formats
   ```python
   [
       (date(2022, 3, 15), date(2022, 3, 20)),  # March 15-20
       date(2022, 6, 15),                        # June 15
       (date(2022, 12, 20), date(2022, 12, 31)) # December 20-31
   ]
   ```

## Methods

### `build_own_values()`

Returns an array of values where:
- Promotional periods have value `self.promo_value`
- Non-promotional periods have value `1.0`

### `get_promo_info()`

Returns a dictionary with information about the configured promotional periods:

```python
info = promo.get_promo_info()
print(info)
# Output:
# {
#     'promo_value': 2.5,
#     'num_promo_periods': 3,
#     'promo_periods': [(15, 17), (32, 35), (48, 50)],
#     'date_range': DatetimeIndex([...]),
#     'num_points': 52
# }
```

## Examples

### Example 1: Random Promotional Campaigns

```python
from fakedemand.factors.promo import Promo

# Create a promotional campaign with 5 random periods
promo = Promo(
    promo_value=2.0,
    num_random_promos=5,
    min_promo_length=2,
    max_promo_length=4,
    random_seed=42
)

# Get the promotional values
values = promo.build_own_values()
print(f"Generated {len(values)} time points")
print(f"Value range: {values.min():.1f} to {values.max():.1f}")

# Visualize the promotional periods
promo.render()
```

### Example 2: Seasonal Promotions

```python
from fakedemand.factors.promo import Promo
from datetime import date

# Define seasonal promotional periods
seasonal_promos = [
    (date(2022, 1, 1), date(2022, 1, 7)),    # New Year Sale
    (date(2022, 7, 1), date(2022, 7, 31)),   # Summer Sale
    (date(2022, 11, 20), date(2022, 12, 31)) # Holiday Season
]

promo = Promo(
    promo_value=1.8,
    promo_periods=seasonal_promos
)

# Get promotional information
info = promo.get_promo_info()
print(f"Configured {info['num_promo_periods']} seasonal promotional periods")
```

### Example 3: Combining with Other Factors

```python
from fakedemand.factors.promo import Promo
from fakedemand.factors.seasonality import Seasonality
from fakedemand.factors.linear_trend import LinearTrend
from fakedemand.series import Row

# Create multiple factors
trend = LinearTrend(descend=False, delta=0.3)
seasonality = Seasonality(peaks=['july', 'december'], amplitude=0.2)
promo = Promo(promo_value=2.0, num_random_promos=3, random_seed=42)

# Create a row with all factors
row = Row(idx=1, factors=[trend, seasonality, promo])

# The factors are automatically applied when creating the row
# Access processed values for each factor
trend_values = trend.processed_values
seasonality_values = seasonality.processed_values
promo_values = promo.processed_values

# Visualize individual factors
trend.render()
seasonality.render()
promo.render()
```

## Feature View and Masked Information

The Promo factor now includes a `feature_view()` method that provides **masked information** suitable for external consumption. This is particularly useful when you want to share data without revealing internal mechanics.

### What is Feature View?

The `feature_view()` method returns a **binary representation** of promotional periods:
- **0**: No promotion active
- **1**: Promotion active

This masks the actual `promo_value` multiplier, providing only the essential information about when promotions occur.

### Using Feature View

```python
from fakedemand.factors.promo import Promo
from datetime import date

# Create a promo factor
promo = Promo(
    promo_value=2.5,  # Internal multiplier (hidden from feature_view)
    promo_periods=[(date(2022, 7, 1), date(2022, 7, 7))]
)

# Get internal values (includes actual promo_value multiplier)
internal_values = promo.own_values
print(f"Internal values: {internal_values[:10]}")
# Output: [1.0, 1.0, 1.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5]

# Get feature view (binary flags only)
feature_view = promo.feature_view()
print(f"Feature view: {feature_view[:10]}")
# Output: [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]

# Get comprehensive masked data
masked_data = promo.get_masked_dataframe()
print(f"Masked data keys: {list(masked_data.keys())}")
# Output: ['original_values', 'feature_view', 'promo_flags', 'date_range']
```

### Integration with RowSet

When using RowSet, the `feature_view()` method is automatically utilized:

```python
from fakedemand.rowset import RowSet, FactorConfig
from fakedemand.factors.promo import Promo

# Create RowSet with promo factors
rowset = RowSet(num_groups=2, rows_per_group=3, random_seed=42)

# Add promo configuration
promo_config = FactorConfig(
    Promo,
    {
        'promo_value': (1.5, 3.0),        # Internal multiplier (hidden)
        'num_random_promos': (2, 4),      # Number of promo periods
        'min_promo_length': (2, 3),       # Min length of promo periods
        'max_promo_length': (4, 6)        # Max length of promo periods
    },
    weight=0.8
)

rowset.add_factor_config(promo_config)
rowset.generate_groups()

# Convert to DataFrame - promo column will contain binary flags
df = rowset.to_dataframe()
print(f"DataFrame columns: {df.columns.tolist()}")
# Output: ['date', 'id', 'sales', 'promo', 'group_id', 'group_config']

# Verify promo column contains only binary values
print(f"Promo column unique values: {df['promo'].unique()}")
# Output: [0, 1]
```

### Benefits of Feature View

1. **Data Privacy**: Internal `promo_value` multipliers are hidden from external consumers
2. **Clean Interface**: External systems only see binary flags (0/1) for promotional periods
3. **Consistent Format**: All promo factors provide the same binary interface regardless of internal configuration
4. **Integration Ready**: Works seamlessly with RowSet and other data export mechanisms

### Use Cases

- **External Data Sharing**: Share promotional data without revealing internal business logic
- **API Responses**: Return clean binary flags for promotional periods
- **Data Export**: Export datasets with masked promotional information
- **Testing**: Test external systems with realistic promotional patterns

## Integration with Existing Code

The Promo factor integrates seamlessly with the existing fakedemand architecture:

1. **Inherits from Factor**: Follows the same interface as other factors
2. **Automatic Date Handling**: Uses the same date range and frequency settings
3. **Combines with Other Factors**: Can be used in Row objects with other factors
4. **Rendering Support**: Includes the same visualization capabilities
5. **Feature View Support**: Provides masked information via `feature_view()` method

## Best Practices

1. **Use Random Seeds**: Set `random_seed` for reproducible results in testing
2. **Avoid Overlapping Periods**: The factor automatically prevents overlapping promotional periods
3. **Consider Date Frequency**: Promotional periods work with any date frequency (daily, weekly, monthly)
4. **Combine Strategically**: Use with Seasonality for realistic promotional patterns
5. **Use Feature View**: Leverage `feature_view()` for external data sharing and clean interfaces

## Error Handling

The Promo factor includes robust error handling:

- **Invalid Date Formats**: Raises `ValueError` for malformed promotional periods
- **Boundary Conditions**: Automatically handles edge cases and boundary conditions
- **Date Conversion**: Gracefully handles date-to-index conversion with fallback logic

## Performance Considerations

- **Efficient Generation**: Random promotional periods are generated efficiently without overlap
- **Memory Usage**: Minimal memory overhead compared to other factors
- **Scalability**: Performance scales linearly with the number of time points
- **Feature View**: Binary flag generation is optimized for large datasets
