HIDDEN_SIZES = (256, 64)
ACTIVATION = "relu"
LEARNING_RATE = 0.1
BATCH_SIZE = 64
SEED = 42

INPUT_SIZE = 784
NUM_CLASSES = 10

# Assignment 2, scenario 2 preprocessing (exp_pca_dim.py): candidate feature
# counts and the component count selected by validation accuracy. The sweep
# (results/logs/pca_sweep_summary_20261227-174125.txt) selected p = 50
# (val_acc 0.6530); scripts accept --components to override.
PCA_COMPONENTS_CANDIDATES = (20, 50, 100, 500)
SELECTED_PCA_COMPONENTS: int | None = 50
