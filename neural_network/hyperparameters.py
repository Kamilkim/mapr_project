"""
Default hyperparameters of train.py (--epochs, --batch, --lr and --filters override them).
"""

first_filter_size = 64

learning_rate = 0.001
weight_decay = 0.01
batch_size = 64
epochs = 30
lr_factor = 0.5
lr_patience = 3
patience = 8  # early stopping

validation_percentage = 0.1
threshold = 0.5
seed = 0
