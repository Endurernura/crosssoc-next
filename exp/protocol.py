"""Single source of truth for the experimental protocol reported in the paper.

Every entry point imports these constants instead of repeating literals, so the
training budget, optimizer settings and fold seeds cannot drift apart between
the training, ablation, aggregation and analysis commands.
"""

# Training budget (Methods: "a maximum of 50 epochs and an early-stopping
# patience of 20" for the main experiments, the component ablations and the
# frozen-representation analyses).
EPOCHS = 50
PATIENCE = 20

# Optimizer and schedule.
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.03
CLIP_NORM = 1.0
SCHEDULE = "cosine"

# Fold seed. Run seeds are 42 + fold for every scenario.
SEED_BASE = 42

# Deterministic source-train subset used for checkpoint selection in the
# cross-year tasks (Methods: "a deterministic 10% of source-training IDs").
TRANSFER_STOP_FRACTION = 0.10
TRANSFER_STOP_SEED = 10_000
