# Aborted exact-env focal sweep (partial)

This exact-environment focal-loss sweep was stopped after the first two folds
completed because `c12zc` was substantially worse than v2 (raw command
accuracy 51.15% vs 67.18%), so the recipe could not win on the 3-fold screen.

Completed folds (no summary.json/metrics.json aggregation):
- `c12zc`: raw command acc 51.15%, macro F1 0.4467, negative rejection 97.96% (raw@74)
- `o08ea`: raw command acc 38.64%, macro F1 0.3339, negative rejection 98.98% (raw@66)
- `v01na`: aborted around epoch 23/80; no held-out evaluation.

Command: `--epochs 80 --batch-size 32 --lr 0.02 --bf16 --val-mode speaker --val-fraction 0.10 --negative-fraction 0.05 --seed 42 --focal-gamma 1.0` with `--threads 4 --num-workers 4`.
