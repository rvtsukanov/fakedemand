#!/usr/bin/env python3
"""
Test demo script for fakedemand package.

This script demonstrates the key features:
- RowSet with per-group factor configurations
- Date period customization
- Factor feature views (LinearTrend labels, Seasonality peaks)
- Noise factor integration
- DataFrame export and visualization
"""

import datetime as dt
import pandas as pd
import matplotlib.pyplot as plt
from fakedemand.rowset import RowSet, GroupFactorConfig
from fakedemand.factors import Seasonality, LinearTrend, Promo, Noise, Sales

def main():
    print("=== fakedemand Test Demo ===\n")
    
    # Create RowSet with custom date period
    print("1. Creating RowSet with custom date period (2021)...")
    rowset = RowSet(
        num_groups=3,
        rows_per_group=4,
        random_seed=42,
        date_left=dt.date(2021, 1, 1),
        date_right=dt.date(2021, 12, 31),
        date_freq='D'
    )
    
    # Configure different groups with explicit factor configs
    print("2. Setting up per-group factor configurations...")
    
    # Group 0: Summer seasonality with upward trend
    rowset.set_group_factor_config(0, {
        Seasonality: {
            'peaks': ['july', 'august'],
            'amplitude': 0.3
        },
        LinearTrend: {
            'descend': False,  # UP trend
            'delta': 0.2
        },
        Promo: {
            'promo_value': 2.0,
            'num_random_promos': 3
        },
        Noise: {
            'noise_level': 0.1,
            'noise_type': 'normal'
        }
    })
    
    # Group 1: Winter seasonality with downward trend
    rowset.set_group_factor_config(1, {
        Seasonality: {
            'peaks': ['december', 'january'],
            'amplitude': 0.4
        },
        LinearTrend: {
            'descend': True,  # DOWN trend
            'delta': 0.3
        },
        Promo: {
            'enabled': False  # No promos
        },
        Noise: {
            'noise_level': 0.15,
            'noise_type': 'uniform'
        }
    })
    
    # Group 2: Single month seasonality (will be converted to int in feature_view)
    rowset.set_group_factor_config(2, {
        Seasonality: {
            'peaks': ['march'],  # Single month -> will be converted to month index (2)
            'amplitude': 0.25
        },
        LinearTrend: {
            'descend': False,
            'delta': 0.1
        },
        Noise: {
            'enabled': False  # No noise
        }
    })
    
    # Groups are automatically generated during initialization
    print("3. Groups generated automatically during RowSet initialization...")
    
    # Show group summary
    print("\n4. Group Summary:")
    summary = rowset.get_group_summary()
    print(summary.to_string(index=False))
    
    # Convert to DataFrame
    print("\n5. Converting to DataFrame...")
    df = rowset.to_dataframe(include_group_info=True)
    print(f"DataFrame shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Show sample data
    print("\n6. Sample data (first 10 rows):")
    print(df[['date', 'id', 'group_id', 'sales', 'trend', 'seasonality']].head(10).to_string(index=False))
    
    # Analyze feature views
    print("\n7. Feature View Analysis:")
    
    # Check LinearTrend labels
    trend_labels = df['trend'].unique()
    print(f"LinearTrend labels: {trend_labels}")
    
    # Check Seasonality peaks
    seasonality_values = df['seasonality'].unique()
    print(f"Seasonality peak values: {seasonality_values}")
    
    # Group statistics
    print("\n8. Group Statistics:")
    group_stats = df.groupby('group_id')['sales'].agg(['count', 'mean', 'std', 'min', 'max'])
    print(group_stats)
    
    # Save to CSV
    print("\n9. Saving to CSV...")
    df.to_csv('test_demo_output.csv', index=False)
    print("Saved to: test_demo_output.csv")
    
    # Create a simple plot
    print("\n10. Creating visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('fakedemand Test Demo Results', fontsize=16)
    
    # Plot 1: Sales by group
    for group_id in range(3):
        group_data = df[df['group_id'] == group_id]
        axes[0, 0].plot(group_data['date'], group_data['sales'], 
                       label=f'Group {group_id}', alpha=0.7)
    axes[0, 0].set_title('Sales by Group')
    axes[0, 0].legend()
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Sales distribution
    axes[0, 1].hist(df['sales'], bins=30, alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('Sales Distribution')
    axes[0, 1].set_xlabel('Sales Value')
    axes[0, 1].set_ylabel('Frequency')
    
    # Plot 3: Trend labels distribution
    trend_counts = df['trend'].value_counts()
    axes[1, 0].bar(trend_counts.index, trend_counts.values)
    axes[1, 0].set_title('Trend Labels Distribution')
    axes[1, 0].set_xlabel('Trend Label')
    axes[1, 0].set_ylabel('Count')
    
    # Plot 4: Seasonality values distribution
    seasonality_counts = df['seasonality'].value_counts()
    axes[1, 1].bar([str(x) for x in seasonality_counts.index], seasonality_counts.values)
    axes[1, 1].set_title('Seasonality Values Distribution')
    axes[1, 1].set_xlabel('Seasonality Value')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('test_demo_plots.png', dpi=150, bbox_inches='tight')
    print("Saved plots to: test_demo_plots.png")
    
    print("\n=== Demo Complete ===")
    print("Files created:")
    print("- test_demo_output.csv (data)")
    print("- test_demo_plots.png (visualizations)")

if __name__ == "__main__":
    main()

