# Step 2 report: targeted weak-class augmentation (v4)

Scope: improve the weak German command classes on the existing earable
recordings **without TTS**, preserving the complete 20-class BC-ResNet
(input `audio` float32 `[1,1,48000]`, output `logits` float32 `[1,20]`,
19 commands + index 19 `20_No_Command`). All work is additive; earlier
`results20*/`, `checkpoints20*/`, and `exports20*/` artifacts (including v3)
were not modified. All v4 artifacts are in `results20_v4/`,
`checkpoints20_v4/`, and `exports20_v4/`.

## Problem

v3 full LOSO weak classes (raw recall / F1, thresholded recall):

| Class | Support | Raw recall | Raw F1 | Thresholded recall |
|---|---:|---:|---:|---:|
| `11_Stop movement` | 22 | 22.73% | 0.2778 | 13.64% |
| `01_Trigger photo` | 66 | 28.79% | 0.3040 | 9.09% |
| `08_Zoom out` | 55 | 29.09% | 0.3951 | 18.18% |

Remaining errors were concentrated in confusable direction/on-off pairs
(illumination on/off, zoom/focus in/out, video on/off, etc.). The approach
therefore keeps the **single complete 20-class model** and training objective,
but oversamples the weakest command classes and applies a mild realistic
augmentation distribution globally to all command classes so that the model
cannot learn a shortcut in which only weak classes appear distorted.

## Implemented v4 additions (default-off, v2/v3 behavior preserved)

- `train_custom.py`: new repeatable `--class-oversample LABEL_OR_INDEX=FACTOR`
  flag (default empty/no-op). Selected command training samples are repeated
  deterministically in the epoch sample list; each copy receives a distinct
  deterministic augmentation RNG stream from its dataset index/epoch. Targets
  are validated against the label list and restricted to command classes
  `0..18`; negatives (class 19) are never oversampled. The original
  unexpanded sample count and the oversample map are recorded in metrics,
  summaries, and logs.
- Existing extended augmentation flags were used for the selected mild recipe
  (global across all command classes): pitch shift `p=0.3`, +/-1.5 semitones;
  VTLP `p=0.2`, alpha 0.95..1.05; synthetic/real RIR `p=0.15`, RT60
  0.1..0.4 s, wet 0.05..0.2; EQ tilt `p=0.2`, +/-1.5. The default v2/v3
  augmentations remain active (time shift, gain, speed, SpecAugment,
  background mixing at `bg_aug_prob=0.25` using only the fixed train pool).
- No TTS samples or external speech corpora were used; all augmented clips are
  derived from existing earable recordings and existing RIR/noise assets.

## Screening on 3 folds (`c12zc`, `o08ea`, `v01na`)

All runs warm-started from v3 fold checkpoints for 20 epochs with
`--warm-start-lr-scale 0.25`, inner speaker-disjoint validation, epoch-0
initial-state retention, temperature calibration, exact v2 environment
(`--threads 4 --num-workers 4 --batch-size 32 --lr 0.02`, `--seed 42`,
`--bf16`, `--val-mode speaker --val-fraction 0.10`,
`--negative-fraction 0.05`), OpenMP/thread env cleared.

| 3-fold screen | Command acc | Command macro F1 | Raw neg rejection | Recommended threshold | Notes |
|---|---:|---:|---:|---:|---|
| v3 stored folds | 57.72% | 0.5568 | 98.98% | 0.48 | epoch-0 reference |
| Continuation control (no oversampling/aug) | 59.75% | 0.5701 | 98.98% | 0.43 | extra-training control |
| Oversampling only (`11=4, 01=2, 08=2`) | 58.23% | 0.5626 | 98.98% | 0.41 | no macro gain over control |
| Weak oversampling + mild augmentation | 59.49% | **0.5891** | **99.19%** | 0.37 | selected |
| Weak oversampling + stronger augmentation | 60.00% | 0.5841 | 98.78% | 0.40 | not selected |

The mild arm was the only arm with a clear macro-F1 gain over the
extra-training control without hurting negative rejection, so it was promoted
to full 11-fold LOSO. Screening artifacts are in
`results20_v4/experiments/screen_v3_*`.

## Full 11-fold LOSO results

Selected recipe: `--class-oversample '11_Stop movement=4'`,
`'01_Trigger photo=2'`, `'08_Zoom out=2'`, plus pitch/VTLP/RIR/EQ as listed
above (global for all command classes). Both full runs warm-start from
`checkpoints20_v3/fold_<speaker>.pt` for 20 epochs.

| Metric | v3 | Continuation control | v4 mild aug | v4 - v3 | v4 - control |
|---|---:|---:|---:|---:|---:|
| 20-class overall accuracy | 64.40% | **66.20%** | 65.89% | +1.49 pp | -0.31 pp |
| 20-class macro F1 | 0.5346 | 0.5610 | **0.5643** | +0.0297 | +0.0033 |
| 19-command raw accuracy | 52.69% | **55.10%** | 54.76% | +2.07 pp | -0.34 pp |
| 19-command raw macro F1 | 0.5122 | 0.5396 | **0.5429** | +0.0307 | +0.0033 |
| Command class-19 rejections | 17/1450 | 14/1450 | **2/1450** | -15 | -12 |
| Raw negative rejection / FAR | **98.98% / 1.02%** | **98.98% / 1.02%** | 98.78% / 1.22% | -0.20 pp | -0.20 pp |
| Raw real_bg / synthetic rejection | 98.15% / 100% | 98.15% / 100% | 97.78% / 100% | -0.37 pp | -0.37 pp |
| Recommended threshold | 0.48 | 0.48 | **0.46** | -0.02 | -0.02 |
| Thresholded command coverage | 50.07% | 52.28% | **53.38%** | +3.31 pp | +1.10 pp |
| Accuracy on accepted commands | 75.21% | 75.20% | **75.32%** | +0.11 pp | +0.12 pp |
| Thresholded command accuracy | 37.66% | 39.31% | **40.21%** | +2.55 pp | +0.90 pp |
| Thresholded command macro F1 | 0.4702 | 0.4874 | **0.5111** | +0.0409 | +0.0237 |
| Thresholded negative rejection | 100.00% | 100.00% | 100.00% | unchanged | unchanged |

Interpretation: most of the aggregate macro gain over v3 comes from plain
extra continuation training (the control also improved). The targeted mild
augmentation adds a smaller but consistent macro/F1 edge over the control and
the largest gains on the original objective: the weak classes and the
thresholded decision metrics.

### Weak-class comparison (full LOSO)

| Class | v3 raw R / F1 / thr R | Control raw R / F1 / thr R | v4 raw R / F1 / thr R |
|---|---|---|---|
| `01_Trigger photo` | 0.288 / 0.304 / 0.091 | 0.364 / 0.366 / 0.091 | **0.470** / **0.367** / **0.182** |
| `08_Zoom out` | 0.291 / 0.395 / 0.182 | 0.345 / 0.452 / 0.218 | **0.400** / **0.478** / **0.273** |
| `11_Stop movement` | 0.227 / 0.278 / 0.136 | 0.318 / 0.378 / 0.182 | **0.591** / **0.456** / **0.409** |

Other command classes were mostly neutral or improved versus v3; the only
notable raw-F1 decline versus v3 was `10_Focus out` (0.5354 -> 0.5039;
`02_Autofocus` recall dropped but precision/F1 increased). All 19 per-command
metrics are in `results20_v4/metrics.json` and `exports20_v4/EXPORT.md`.

### Per-fold raw command F1 (v3 / control / v4; selected epoch)

| Fold | v3 | Control | v4 | Selected epoch v4 |
|---|---:|---:|---:|---:|
| `a10og` | 0.294 | 0.357 | **0.389** | 10 |
| `c12zc` | 0.607 | 0.607 | 0.607 | 0 (retained v3) |
| `e06ar` | 0.639 | 0.639 | **0.751** | 13 |
| `i08uu` | 0.487 | 0.487 | **0.541** | 2 |
| `l04ac` | 0.494 | **0.678** | 0.494 | 0 (retained v3) |
| `l11it` | 0.593 | **0.636** | 0.593 | 0 (retained v3) |
| `o08ea` | 0.257 | **0.296** | 0.287 | 14 |
| `r09aa` | **0.420** | **0.420** | 0.357 | 20 |
| `r10uo` | 0.296 | 0.280 | **0.322** | 7 |
| `u07ua` | 0.485 | **0.506** | 0.504 | 13 |
| `v01na` | 0.769 | 0.787 | **0.828** | 17 |

V4 improved over v3 on 7 folds, tied 3 (kept epoch-0 v3 state), and
regressed on 1 (`r09aa`, -0.063 F1). Against the control, v4 is better on 5
folds, worse on 4, and tied on 2; per-fold variance remains substantial, which
is why the decision relies on the aggregate and weak-class metrics rather than
a single fold.

## Final all-speaker v4 model

Command: `--train-all`, 20-epoch continuation from
`checkpoints20_v3/final_all.pt` with the same recipe (batch 32, AdamW base
lr 0.02 scaled by 0.25, seed 42, bf16, exact v2 environment, speaker-disjoint
inner validation `--val-mode speaker --val-fraction 0.10`, temperature
calibration, epoch-0 initial-state retention).

- Checkpoint: `checkpoints20_v4/final_all.pt`
- Inner validation speakers: `['i08uu']` (132 commands; excluded from
  training). Original training split: 1,318 commands from the other 10
  speakers; after weak-class oversampling: 1,488 command slots per epoch plus
  78 negatives (effective negative fraction 0.0498).
- Selected epoch: 6 (`raw`), inner-val command accuracy 61.36%, inner-val
  selection score 0.7280 (initial v3 state score 0.6848). Temperature
  calibration T=0.737 (inner-val NLL 0.5210 -> 0.4752); as in v3, raw logits
  and the uncalibrated OOF threshold are exported.
- Export: `exports20_v4/bcresnet20_v4.onnx` and `.tflite` (20 classes,
  embedded fixed-op log-mel, input `audio` `[1,1,48000]`, output `logits`
  `[1,20]` raw logits, label 19 = `20_No_Command`). Frontend parity max abs
  error 2.77e-5; ONNX/TFLite/PyTorch parity max abs logit error <= 5.72e-6,
  top-1 agreement 1.0 on 64 verification samples. Exported threshold is
  **0.46** from LOSO OOF tuning. Details and per-command tables are in
  `exports20_v4/EXPORT.md`.

## Artifacts

- `results20_v4/`: full LOSO metrics/confusion matrices/OOF predictions from
  the selected full run, final training summary/log, specs/commands, and
  `experiments/` with the 3-fold screens plus full 11-fold selected and control
  runs.
- `checkpoints20_v4/final_all.pt`: final all-speaker model.
- `exports20_v4/`: ONNX/TFLite models, labels, export manifest, metrics,
  confusion matrices, `onnx2tf.log`, `EXPORT.md`.
- Preserved v3 artifacts remain in `results20_v3/`, `checkpoints20_v3/`,
  `exports20_v3/`.

## Caveats / decision

- The recipe is a continuation of v3, not a from-scratch retrain; gains
  include the effect of additional epochs, and the no-augmentation control
  isolates only the incremental augmentation effect.
- Raw negative rejection dropped by one clip on the fixed 491-clip held-out
  pool (5 -> 6 false accepts; thresholded rejection remains 100%), and
  `r09aa` regressed. `11_Stop movement` still has only 22 clips; despite the
  large recall improvement, more variants should be collected.
- No TTS or OOV speech corpus was added; unknown speech rejection still relies
  on the confidence threshold. Only one real background recording is
  available.
- **Decision:** adopt v4 as the current single 20-class model. It improves the
  original weak-class objective (especially `11_Stop movement` thresholded
  recall 13.6% -> 40.9%), raises thresholded command accuracy/F1 and macro
  F1 over both v3 and the extra-training control, and preserves the deployment
  contract. Threshold policy changes from 0.48 to 0.46.
