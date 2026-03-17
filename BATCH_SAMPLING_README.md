# Batch Sampling for Neural Network Training

This document describes the batch sampling functionality added to the `RowSet` class for neural network training purposes.

## Overview

The batch sampling system provides:
- **Stratified sampling by groups**: Ensures representation from all groups in each batch
- **Consistent randomness**: Reproducible results between calls with the same seed
- **Configurable batch size**: Hyperparameter that can be easily adjusted
- **Batch iteration**: Simple iteration over batches for training loops
- **Robust randomness handling**: Prevents failures due to random state issues

## Key Components

### 1. RowSet Methods

#### `create_batch_sampler()`
Creates a `BatchSampler` instance for training.

```python
batch_sampler = rowset.create_batch_sampler(
    batch_size=32,
    shuffle=True,
    drop_last=False,
    random_seed=42
)
```

**Parameters:**
- `batch_size`: Number of samples per batch
- `shuffle`: Whether to shuffle data between epochs
- `drop_last`: Whether to drop incomplete final batch
- `random_seed`: Seed for reproducible shuffling

#### `get_batch()`
Retrieves a single batch of data.

```python
features, targets = rowset.get_batch(
    batch_size=32,
    batch_idx=0,
    shuffle=True,
    random_seed=42
)
```

**Returns:** Tuple of `(features, targets)` as numpy arrays

#### `get_stratified_batch()`
Retrieves a stratified batch ensuring representation from all groups.

```python
features, targets = rowset.get_stratified_batch(
    batch_size=32,
    batch_idx=0,
    shuffle=True,
    random_seed=42
)
```

### 2. BatchSampler Class

A dedicated class for managing batch iteration during training.

#### Basic Usage
```python
# Create sampler
sampler = rowset.create_batch_sampler(batch_size=32, random_seed=42)

# Iterate over batches for one epoch
for batch_idx, (features, targets) in enumerate(sampler):
    # Your training code here
    loss = model.forward(features, targets)
    # ... backprop, etc.

# Reset for next epoch
sampler.reset_epoch()
```

#### Methods
- `__len__()`: Returns number of batches per epoch
- `__iter__()`: Iterates over batches for one epoch
- `get_stratified_batch(batch_idx)`: Gets stratified batch by index
- `reset_epoch()`: Resets epoch counter and shuffle indices
- `set_random_seed(seed)`: Updates random seed

## Features

### Stratified Sampling
Each batch contains samples from all groups, ensuring balanced representation:

```python
# With 4 groups and batch_size=8:
# Batch 0: [2, 2, 2, 2] samples from groups [0, 1, 2, 3]
# Batch 1: [2, 2, 2, 2] samples from groups [0, 1, 2, 3]
# etc.
```

### Consistent Randomness
- Same seed produces identical results across calls
- Different epochs get different shuffles (epoch-specific seeds)
- Random state is properly managed to prevent failures

### Flexible Batch Sizes
- Configurable batch size as a hyperparameter
- Handles incomplete final batches gracefully
- Option to drop incomplete batches

## Usage Examples

### Basic Training Loop
```python
# Create RowSet and batch sampler
rowset = create_sample_rowset(num_groups=3, rows_per_group=10, random_seed=42)
sampler = rowset.create_batch_sampler(batch_size=16, random_seed=123)

# Training loop
num_epochs = 10
for epoch in range(num_epochs):
    epoch_loss = 0.0
    
    # Iterate over batches
    for batch_idx, (features, targets) in enumerate(sampler):
        # Forward pass
        predictions = model(features)
        loss = loss_function(predictions, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        epoch_loss += loss.item()
    
    print(f"Epoch {epoch}: Loss = {epoch_loss / len(sampler):.4f}")
    
    # Reset for next epoch
    sampler.reset_epoch()
```

### Manual Batch Access
```python
# Get specific batches
for batch_idx in range(len(sampler)):
    features, targets = sampler.get_batch(
        batch_size=16,
        batch_idx=batch_idx,
        shuffle=True,
        random_seed=42
    )
    # Process batch...
```

### Stratified Sampling
```python
# Ensure balanced group representation
for batch_idx in range(len(sampler)):
    features, targets = sampler.get_stratified_batch(batch_idx)
    # Each batch has samples from all groups
```

## Error Handling

The system handles various edge cases gracefully:

- **Empty data**: Raises `ValueError` with descriptive message
- **Invalid batch indices**: Raises `IndexError` for out-of-range requests
- **Missing target column**: Raises `ValueError` if 'sales' column not found
- **Random state issues**: Uses local random states to prevent conflicts

## Performance Considerations

- **Memory efficient**: Generates batches on-demand rather than pre-allocating
- **Fast iteration**: Uses numpy arrays for efficient data handling
- **Minimal overhead**: Batch sampling adds minimal computational cost

## Integration with ML Frameworks

The batch sampler is designed to work seamlessly with popular ML frameworks:

### PyTorch
```python
# Convert to PyTorch tensors
for features, targets in sampler:
    features_tensor = torch.from_numpy(features).float()
    targets_tensor = torch.from_numpy(targets).float()
    # ... training code
```

### TensorFlow/Keras
```python
# Convert to TensorFlow tensors
for features, targets in sampler:
    features_tensor = tf.convert_to_tensor(features, dtype=tf.float32)
    targets_tensor = tf.convert_to_tensor(targets, dtype=tf.float32)
    # ... training code
```

### Scikit-learn
```python
# Use directly with numpy arrays
for features, targets in sampler:
    # features and targets are already numpy arrays
    # ... training code
```

## Best Practices

1. **Set random seeds**: Always set `random_seed` for reproducible results
2. **Reset between epochs**: Call `sampler.reset_epoch()` after each epoch
3. **Consistent batch sizes**: Use the same batch size throughout training
4. **Handle incomplete batches**: Consider `drop_last=True` for consistent batch sizes
5. **Monitor group balance**: Use stratified sampling when group balance is important

## Troubleshooting

### Common Issues

1. **Batches have different sizes**: Set `drop_last=True` or ensure total samples is divisible by batch size
2. **Inconsistent results**: Check that you're using the same random seed
3. **Memory issues**: Reduce batch size or use smaller RowSet
4. **Group imbalance**: Use `get_stratified_batch()` instead of `get_batch()`

### Debugging

```python
# Check batch sampler state
print(f"Total samples: {sampler.total_samples}")
print(f"Batch size: {sampler.batch_size}")
print(f"Number of batches: {len(sampler)}")
print(f"Current epoch: {sampler.current_epoch}")

# Verify data shapes
for features, targets in sampler:
    print(f"Features: {features.shape}, Targets: {targets.shape}")
    break
```

## Example Script

Run the complete example:
```bash
python examples/batch_sampling_example.py
```

This demonstrates all the functionality described above with practical examples.
