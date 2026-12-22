# BC-ResNet-20 v4 export and inference contract (NeuroClutch)

This document describes the **20-class v4** German keyword-spotting model and
the deployment contract for the NeuroClutch Flutter/Android app
(`/home/felix/Documents/Wearables/OpenEarable_App/open_wearable`, under
`lib/apps/neuroclutch/`).

The v4 model keeps the 19 German commands at indices `0..18` unchanged and
index `19` = **`20_No_Command`** (silence / background noise / no-command).
It is a **single complete 20-class model**, not an ensemble, teacher, or
distillation student, and not a separate weak-class model.

V4 is a 20-epoch continuation of the preserved v3 all-speaker checkpoint with
targeted weak-class oversampling and mild realistic augmentation applied
globally to all command classes. Earlier artifacts in `results/`,
`checkpoints/`, `exports/`, `results20/`, `checkpoints20/`, `exports20/`,
`results20_v2/`, `checkpoints20_v2/`, `exports20_v2/`, `results20_v3/`,
`checkpoints20_v3/`, and `exports20_v3/` were not modified.

## Artifacts

All new deployment artifacts are in `exports20_v4/`:

| File | Description |
|---|---|
| `bcresnet20_v4.tflite` | Primary Android artifact: TFLite/LiteRT float32, fixed-op log-mel frontend embedded |
| `bcresnet20_v4.onnx` | Canonical verified ONNX artifact (opset 17), identical input/output contract |
| `labels.json` | JSON object mapping `"0"`..`"19"` to labels; `"19": "20_No_Command"` |
| `export_manifest.json` | Tensor shapes/dtypes, mel parameters, parity results, threshold policy, model metadata |
| `metrics.json` | Full 11-fold LOSO metrics, negative metrics/splits, threshold sweep, calibration, comparison data |
| `confusion_matrix.csv`, `confusion_matrix.png` | 20x20 LOSO confusion matrix (rows = true, columns = predicted) |
| `confusion_matrix_commands.csv/png` | 19-command-only confusion matrix |
| `EXPORT.md` | This document |
| `onnx2tf.log` | Conversion log for the ONNX -> TFLite step |

Training/evaluation artifacts are in `results20_v4/` and
`checkpoints20_v4/`:

- `results20_v4/out_of_fold_predictions.csv`: OOF command and fixed held-out
  negative rows with `prob_0`..`prob_19`.
- `results20_v4/metrics.json`, `labels.json`, `confusion_matrix*.csv/png`,
  `folds/fold_<speaker>.json`.
- `results20_v4/dataset_validation.json`, `negative_pool.json`,
  `negative_split.csv`, `final_train_summary.json`,
  `final_experiment_spec.json`, `commands.txt`.
- `results20_v4/STEP2_REPORT.md`: step-2 experiment log, weak-class analysis,
  screening/full-LOSO results, and decision.
- `results20_v4/experiments/`: 3-fold screens and full 11-fold selected and
  continuation-control runs.
- `checkpoints20_v4/final_all.pt` (deployment model, all-speaker continuation).

## Input contract

| Property | Value |
|---|---|
| Tensor name | `audio` |
| Shape | `[1, 1, 48000]` (batch, channel, samples) - fixed batch 1 |
| Dtype | `float32` |
| Audio format | Mono, 16 kHz, 3.000 s, PCM16 source |
| Normalization | `int16_sample / 32768.0` (range `[-1.0, 1.0)`) |
| Ordering | sample-major time sequence `[0 .. 47999]`, no transpose |

Feed the raw 3.0 s window directly; do **not** compute an STFT or mel
spectrogram in Dart/Kotlin. The exported graph contains the complete frontend.
If a captured buffer is shorter than 48,000 samples, zero-pad at the end; if
longer, take the first 48,000 samples.

### Embedded log-mel frontend

Fixed float32 operations (reflect Pad, Slice, Concat, MatMul, Mul/Add,
Transpose, Log), no custom ops, matching `utils.LogMel` / torchaudio defaults:

- `sample_rate = 16000`; `n_fft = 512`, `win_length = 480`, `hop_length = 160`
- `n_mels = 40`, `power = 2.0`, Hann window centered in the 512-sample FFT frame
- `center = True`, reflect padding; HTK mel scale, `f_min = 0`, `f_max = 8000`
- `log(mel_power + 1e-6)` (natural log); internal feature shape `[1, 1, 40, 301]`

## Output contract

| Property | Value |
|---|---|
| Tensor name | `logits` |
| Shape | `[1, 20]` |
| Dtype | `float32` |
| Activation | **Raw logits** (no softmax in the graph) |

Class index mapping (also in `exports20_v4/labels.json`):

| Index | Label | Index | Label |
|---:|---|---:|---|
| 0 | `01_Trigger photo` | 10 | `11_Stop movement` |
| 1 | `02_Autofocus` | 11 | `12_Reduce illumination` |
| 2 | `03_Move right` | 12 | `13_Increase illumination` |
| 3 | `04_Move left` | 13 | `14_Illumination on` |
| 4 | `05_Move forward` | 14 | `15_Illumination off` |
| 5 | `06_Move backward` | 15 | `16_Fluorescence on` |
| 6 | `07_Zoom in` | 16 | `17_Fluorescence off` |
| 7 | `08_Zoom out` | 17 | `18_Video on` |
| 8 | `09_Focus in` | 18 | `19_Video off` |
| 9 | `10_Focus out` | 19 | `20_No_Command` |

Compute softmax over all **20** logits (subtract max for stability):

```text
p = exp(logits - max(logits)); p = p / sum(p)
top1 = argmax(p); confidence = max(p)
```

## Class-19 rejection and threshold policy

1. Compute softmax over all 20 logits.
2. If `top1 == 19` (`20_No_Command`), **always reject** as silence /
   background noise / no-command, regardless of the threshold. Class 19 must
   **never** dispatch an action.
3. Otherwise `top1` is a command (`0..18`): accept and dispatch it only if
   `confidence >= threshold`; otherwise report uncertain / ask to repeat
   (never dispatch).

- **Recommended threshold: `0.46`**, tuned on LOSO out-of-fold predictions and
  stored in `export_manifest.json` (`confidence_threshold.recommended`) and
  `results20_v4/metrics.json` (`recommended_threshold`). `predict_wav.py`
  auto-detects v4 model paths and reads the v4 threshold.
- Selection rule: lowest threshold with accepted-command accuracy >= target
  (75%), command coverage >= 25% and held-out negative FAR <= 1%; if the target
  is unreachable, relax the accepted-command accuracy target to the best
  achievable under the coverage and FAR constraints. Class-19 argmax always
  rejects; command predictions are accepted only if top-1 softmax probability
  >= threshold.
- At threshold `0.46`: command coverage 53.38%, accepted-command accuracy
  75.32%, thresholded command accuracy 40.21%, thresholded command macro F1
  0.5111, held-out negative rejection 100.00% (FAR 0.00%). Command rejections
  total 676/1450 (46.6%: 2 class-19 argmax + 674 below threshold).
- The threshold is a **runtime policy parameter**, not baked into the model.
  Keep the class-19 hard reject rule independent of the threshold.
- The threshold is not an OOV speech detector: no OOV speech corpus exists.
- **Temperature calibration (inner validation only):** `--calibrate-temperature`
  fitted one scalar temperature per LOSO fold on the speaker-disjoint
  inner-validation commands + fixed validation noise pool; the final
  all-speaker model temperature is T=0.737 (inner-val NLL 0.5210 -> 0.4752).
  Calibration is monotonic, so raw argmax metrics are unchanged. As with v3,
  the export ships raw logits and uses the uncalibrated `0.46` runtime policy;
  no app-side temperature scaling is required.

Example CLI:

```bash
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20_v4/bcresnet20_v4.onnx --json
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20_v4/bcresnet20_v4.tflite --threshold 0.46
# v3/v2 remain supported via explicit model path:
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20_v3/bcresnet20_v3.onnx
```

## Negative data, split, and training configuration

- Real background source: `data/NeuroOP_Geräusche_echt_241111.m4a`, decoded
  once via GStreamer to cached 16 kHz mono PCM16 WAV. All audio is read with
  `soundfile`; `torchaudio.load()` is never used.
- Fixed non-overlapping 3.0 s windows: **1345** windows; deterministic
  SHA-256 hash-ranked split fixed across all LOSO folds: **941 / 134 / 270**
  real windows for train / val / held-out eval (~70/10/20), fully disjoint.
  Held-out eval and val noise are never used for training (including command
  background augmentation).
- Class-19 mix: 55% real background / 45% deterministic synthetic white+pink
  Gaussian noise across RMS levels -75..-35 dBFS. Pool sizes: train 1711,
  val 244, eval 491; synthetic clips are deterministic and eval clips are fixed
  across folds.
- Command-class baseline augmentation: unchanged v2/v3 defaults
  (`bg_aug_prob=0.25`, SNR 5-20 dB, 75% real / 25% synthetic, train noise pool
  only; time shift 0.15; gain 0.85-1.15; speed 0.95-1.05; SpecAugment prob
  0.25, 1 freq mask param 2, 1 time mask param 10).
- **V4 targeted recipe:** global mild extended augmentation across all
  command classes (pitch `p=0.3`, +/-1.5 semitones; VTLP `p=0.2`, alpha
  0.95..1.05; RIR `p=0.15`, RT60 0.1..0.4 s, wet 0.05..0.2; EQ tilt `p=0.2`,
  +/-1.5), plus deterministic per-epoch oversampling of the weakest command
  classes: `11_Stop movement=4`, `01_Trigger photo=2`, `08_Zoom out=2`.
  Negatives are not oversampled and no TTS/external speech was used. With no
  `--class-oversample` flags and no extended augmentation flags, v2/v3
  behavior is unchanged.
- Training negative quota: `--negative-fraction 0.05` (final model effective
  fraction 0.0498: 78 negatives alongside 1,488 expanded command slots per
  epoch), deterministic per-epoch rotation.
- **V4 training protocol:** same inner validation as v2/v3
  (`--val-mode speaker --val-fraction 0.10`: one training-pool speaker selected
  deterministically by SHA-256 ranking is excluded from training/checkpoint
  selection, plus the fixed validation noise pool). Balanced checkpoint score
  = 0.40 * command accuracy + 0.30 * command macro F1 + 0.30 * negative
  rejection. Held-out speaker commands and fixed held-out noise pool are never
  used for training or selection. Each fold model was warm-started from its
  corresponding v3 fold checkpoint (`checkpoints20_v3/fold_<speaker>.pt`) and
  trained for 20 additional epochs (batch 32, AdamW lr 0.02 scaled by 0.25 to
  0.005, warmup 2, cosine LR, weight decay 0.01, label smoothing 0.05,
  tau 1.0, CPU bf16, seed 42, exact v2 execution environment `--threads 4
  --num-workers 4`, OpenMP/thread env cleared, 2 fold jobs concurrent).
  Warm-start initialization is evaluated on inner validation and kept as an
  epoch-0 candidate; 3 folds (`c12zc`, `l04ac`, `l11it`) retained the v3 state.
- **Final all-speaker deployment model:** warm-started from
  `checkpoints20_v3/final_all.pt`, same 20-epoch continuation and
  `--calibrate-temperature`, validation speaker `i08uu` (132 validation
  commands + fixed validation noise pool), training split 1,318 original
  commands (1,488 expanded slots) from the other 10 speakers + 78 negatives
  per epoch. Best epoch 6, inner-val command accuracy 61.36%, selection score
  0.7280.

## Verification and parity

Numeric parity was checked on **64 deterministic held-out samples** (48
command WAVs from the speaker-disjoint final-validation speaker `i08uu`,
excluded from final training, + 16 held-out negative clips: 8 real_bg, 8
synthetic), normalized PCM16/32768 and decoded with `soundfile`:

| Check | Max abs error | Mean abs error | Top-1 agreement |
|---|---:|---:|---:|
| Export log-mel vs `utils.LogMel` | 2.765656e-05 | 1.907313e-07 | - |
| Export wrapper vs raw PyTorch (logits) | 5.722046e-06 | 7.530816e-07 | 1.000 |
| ONNX (onnxruntime) vs PyTorch export wrapper | 5.006790e-06 | 6.180751e-07 | 1.000 |
| ONNX vs raw PyTorch model | 5.245209e-06 | 8.355699e-07 | 1.000 |
| TFLite (LiteRT/TFLite) vs ONNX | 4.768372e-06 | 7.857722e-07 | 1.000 |
| TFLite vs PyTorch | 4.768372e-06 | 6.545670e-07 | 1.000 |

- ONNX opset: `[['ai.onnx', 17]]`; verified with onnxruntime
  CPUExecutionProvider.
- TFLite status: **ok**; converter `onnx2tf (flatbuffer_direct, float32)` with
  `onnx2tf -kat audio`; input `{'name': 'audio', 'shape': [1, 1, 48000],
  'dtype': 'float32'}`; output `{'name': 'logits', 'shape': [1, 20],
  'dtype': 'float32'}`.
- Model sizes: `bcresnet20_v4.onnx` 1195096 bytes, `bcresnet20_v4.tflite`
  1184748 bytes.
- CLI smoke test: on held-out clip
  `01_Trigger photo/Aufnahme machen/i08uu.wav`, ONNX/TFLite/PyTorch all
  predict `01_Trigger photo` with probability ~0.5214 and auto-detected
  threshold 0.46.
- The NeuroClutch Flutter app has been updated to bundle the v4 TFLite asset
  and threshold `0.46` (see app `lib/apps/neuroclutch/README.md`).

## LOSO evaluation summary

Full 11-speaker leave-one-speaker-out evaluation (20-epoch continuation per
fold from the corresponding v3 fold checkpoint with the v4 recipe above,
exact `--threads 4 --num-workers 4` environment), plus fixed held-out negative
evaluation:

- Evaluated: 1450 command clips + 491 held-out negative clips = 1941 samples.
  Each fixed held-out negative item is assigned to exactly one OOF fold by
  deterministic hash for OOF aggregation; per-fold negative metrics are also
  reported over the full held-out pool.
- **20-class overall accuracy: 65.89%**, 20-class macro F1 **0.5643**.
- **19-command-only raw accuracy: 54.76%**; **command macro F1 0.5429**.
  Only 2/1450 (0.14%) commands were rejected by class-19 argmax (v3: 17).
- At recommended threshold **0.46**: command coverage 53.38%,
  accepted-command accuracy 75.32%, thresholded command accuracy 40.21%,
  thresholded command macro F1 0.5111; command rejections total 676/1450
  (46.6%: 2 class-19 argmax + 674 below threshold).
- **Held-out negative rejection raw argmax: 98.78%**, **FAR 1.22%**
  (485/491 rejected; 6 false accepts). Breakdown: real_bg 97.78% / FAR 2.22%
  (264/270); white 100.00%; pink 100.00%.
- **Held-out negative rejection at threshold 0.46: 100.00%**, **FAR 0.00%**
  across real_bg, white, pink.

### Comparison to preserved v3 and continuation control

| Metric | v3 | Control (20-epoch no-aug) | v4 | Delta (v4-v3) |
|---|---:|---:|---:|---:|
| 20-class overall accuracy | 64.40% | 66.20% | 65.89% | +1.49 pp |
| 20-class macro F1 | 0.5346 | 0.5610 | **0.5643** | +0.0297 |
| 19-command raw accuracy | 52.69% | 55.10% | 54.76% | +2.07 pp |
| 19-command raw macro F1 | 0.5122 | 0.5396 | **0.5429** | +0.0307 |
| Command class-19 rejections | 17/1450 | 14/1450 | **2/1450** | -15 |
| Raw negative rejection / FAR | 98.98% / 1.02% | 98.98% / 1.02% | 98.78% / 1.22% | -0.20 pp |
| Recommended threshold | 0.48 | 0.48 | 0.46 | -0.02 |
| Thresholded command coverage | 50.07% | 52.28% | 53.38% | +3.31 pp |
| Accuracy on accepted commands | 75.21% | 75.20% | 75.32% | +0.11 pp |
| Thresholded command accuracy | 37.66% | 39.31% | **40.21%** | +2.55 pp |
| Thresholded command macro F1 | 0.4702 | 0.4874 | **0.5111** | +0.0409 |
| Thresholded negative rejection | 100.00% | 100.00% | 100.00% | unchanged |

Most of the overall aggregate gain versus v3 comes from the extra 20
continuation epochs (control). The targeted mild recipe adds a small macro-F1
edge over control and larger gains on the original weak-class and thresholded
objectives.

### Weak classes (full LOSO)

| Class | v3 raw recall / F1 / thr recall | Control raw R / F1 / thr R | v4 raw recall / F1 / thr recall |
|---|---|---|---|
| `01_Trigger photo` | 28.79% / 0.3040 / 9.09% | 36.36% / 0.3660 / 9.09% | **46.97% / 0.3669 / 18.18%** |
| `08_Zoom out` | 29.09% / 0.3951 / 18.18% | 34.55% / 0.4520 / 21.82% | **40.00% / 0.4783 / 27.27%** |
| `11_Stop movement` | 22.73% / 0.2778 / 13.64% | 31.82% / 0.3780 / 18.18% | **59.09% / 0.4561 / 40.91%** |

### Per-speaker command accuracy (LOSO)

| Speaker | v3 raw accuracy | v4 raw accuracy | Raw delta | v4 thresholded accuracy | v4 thresholded coverage | v4 accuracy on accepted |
|---|---:|---:|---:|---:|---:|---:|
| `a10og` | 34.85% | 45.45% | +10.61 pp | 26.52% | 40.9% | 64.81% |
| `c12zc` | 65.65% | 65.65% | +0.00 pp | 48.85% | 60.3% | 81.01% |
| `e06ar` | 66.67% | 75.76% | +9.09 pp | 68.94% | 81.1% | 85.05% |
| `i08uu` | 51.52% | 53.79% | +2.27 pp | 41.67% | 56.8% | 73.33% |
| `l04ac` | 54.55% | 54.55% | +0.00 pp | 44.70% | 62.1% | 71.95% |
| `l11it` | 63.36% | 63.36% | +0.00 pp | 48.85% | 63.4% | 77.11% |
| `o08ea` | 30.30% | 30.30% | +0.00 pp | 15.15% | 28.8% | 52.63% |
| `r09aa` | 46.97% | 40.91% | -6.06 pp | 21.97% | 31.8% | 69.05% |
| `r10uo` | 36.36% | 36.36% | +0.00 pp | 19.70% | 37.9% | 52.00% |
| `u07ua` | 52.27% | 53.79% | +1.52 pp | 34.09% | 43.9% | 77.59% |
| `v01na` | 77.27% | 82.58% | +5.30 pp | 71.97% | 80.3% | 89.62% |

### Per-command metrics (19 commands, LOSO)

| # | Command | Support | Precision | Recall | F1 | Thresholded recall |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `01_Trigger photo` | 66 | 0.3010 | 0.4697 | 0.3669 | 0.1818 |
| 1 | `02_Autofocus` | 77 | 0.6071 | 0.4416 | 0.5113 | 0.2857 |
| 2 | `03_Move right` | 66 | 0.6727 | 0.5606 | 0.6116 | 0.3939 |
| 3 | `04_Move left` | 66 | 0.5781 | 0.5606 | 0.5692 | 0.3788 |
| 4 | `05_Move forward` | 87 | 0.6593 | 0.6897 | 0.6742 | 0.5747 |
| 5 | `06_Move backward` | 88 | 0.5521 | 0.6023 | 0.5761 | 0.3750 |
| 6 | `07_Zoom in` | 87 | 0.5455 | 0.6897 | 0.6091 | 0.5632 |
| 7 | `08_Zoom out` | 55 | 0.5946 | 0.4000 | 0.4783 | 0.2727 |
| 8 | `09_Focus in` | 77 | 0.6061 | 0.5195 | 0.5594 | 0.3636 |
| 9 | `10_Focus out` | 66 | 0.5246 | 0.4848 | 0.5039 | 0.3939 |
| 10 | `11_Stop movement` | 22 | 0.3714 | 0.5909 | 0.4561 | 0.4091 |
| 11 | `12_Reduce illumination` | 88 | 0.4639 | 0.5114 | 0.4865 | 0.3182 |
| 12 | `13_Increase illumination` | 88 | 0.4737 | 0.5114 | 0.4918 | 0.2955 |
| 13 | `14_Illumination on` | 77 | 0.5672 | 0.4935 | 0.5278 | 0.4156 |
| 14 | `15_Illumination off` | 77 | 0.6167 | 0.4805 | 0.5401 | 0.3636 |
| 15 | `16_Fluorescence on` | 99 | 0.4453 | 0.6162 | 0.5169 | 0.4646 |
| 16 | `17_Fluorescence off` | 77 | 0.7200 | 0.4675 | 0.5669 | 0.3766 |
| 17 | `18_Video on` | 99 | 0.6126 | 0.6869 | 0.6476 | 0.6364 |
| 18 | `19_Video off` | 88 | 0.7895 | 0.5114 | 0.6207 | 0.4091 |

### Threshold sweep (OOF, selected points)

| Threshold | Command coverage | Accuracy on accepted | Thresholded command accuracy | Negative rejection | Negative FAR |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 99.9% | 54.83% | 54.76% | 98.78% | 1.22% |
| 0.25 | 91.0% | 58.45% | 53.17% | 99.39% | 0.61% |
| 0.30 | 81.2% | 62.48% | 50.76% | 99.80% | 0.20% |
| 0.35 | 72.2% | 66.48% | 48.00% | 99.80% | 0.20% |
| 0.40 | 62.6% | 70.59% | 44.21% | 100.00% | 0.00% |
| 0.45 | 54.6% | 74.97% | 40.90% | 100.00% | 0.00% |
| **0.46** | **53.4%** | **75.32%** | **40.21%** | **100.00%** | **0.00%** |
| 0.50 | 46.4% | 77.56% | 36.00% | 100.00% | 0.00% |
| 0.60 | 34.4% | 83.17% | 28.62% | 100.00% | 0.00% |
| 0.70 | 23.8% | 89.28% | 21.24% | 100.00% | 0.00% |
| 0.80 | 13.1% | 95.26% | 12.48% | 100.00% | 0.00% |

The full 0.01-step sweep is in `exports20_v4/metrics.json` under
`threshold_analysis`.

## Limitations

- **No out-of-vocabulary (OOV) speech corpus.** The model was not trained on
  non-command speech; unknown speech rejection relies on the confidence
  threshold. No TTS or synthetic speech was added.
- **One real background recording only** (`NeuroOP_Geräusche_echt_241111.m4a`,
  ~67 min). Train/val/eval windows are disjoint time segments of the same
  recording/environment, not independent devices or operating rooms.
- **Synthetic white/pink noise is not a substitute for real device/OR acoustic
  conditions.** Real-device and operating-room data should be collected and
  evaluated before deployment.
- **Limited speakers and variants:** 11 speakers, 1,450 command clips;
  `11_Stop movement` still has only 22 clips. Despite the large recall gain,
  collect more variants before relying on it.
- **Per-speaker variance:** v4 raw accuracy spans 30.30%-82.58%; `r09aa`
  regressed versus v3 (-6.06 pp) and 3 folds retained the v3 epoch-0 state.
- **Raw negative rejection** is slightly lower than v3/control on the fixed
  held-out pool (5 -> 6 false accepts out of 491, real background only);
  thresholded rejection remains 100%.
- **Final model validation split:** the final all-speaker model uses speaker
  `i08uu` as its speaker-disjoint inner-validation split and trains on 1,318
  original commands (1,488 expanded slots) from the other 10 speakers; `i08uu`
  is therefore not in the final model's training set.
- **Continuation caveat:** v4 warm-starts from v3 checkpoints and trains a
  short second continuation; it is not a from-scratch retrain, and most of the
  aggregate gain over v3 comes from additional training. Multi-seed variance
  replicates were not run.
- **Overall 20-class accuracy is not comparable to the 19-class baseline.**

## Reproduce / re-export

```bash
# Full 11-fold v4 LOSO continuation from v3 fold checkpoints
.venv/bin/python train_custom.py \
  --epochs 20 --batch-size 32 --num-workers 4 --threads 4 \
  --lr 0.02 --bf16 --val-mode speaker --val-fraction 0.10 \
  --negative-fraction 0.05 --seed 42 --tau 1.0 \
  --warm-start-dir checkpoints20_v3 --warm-start-lr-scale 0.25 \
  --calibrate-temperature \
  --class-oversample '11_Stop movement=4' \
  --class-oversample '01_Trigger photo=2' \
  --class-oversample '08_Zoom out=2' \
  --pitch-prob 0.3 --pitch-semitones-min -1.5 --pitch-semitones-max 1.5 \
  --vtlp-prob 0.2 --vtlp-alpha-min 0.95 --vtlp-alpha-max 1.05 \
  --rir-prob 0.15 --rir-rt60-min 0.1 --rir-rt60-max 0.4 \
  --rir-wet-min 0.05 --rir-wet-max 0.2 \
  --eq-prob 0.2 --eq-tilt-min -1.5 --eq-tilt-max 1.5 \
  --results-dir results20_v4 --checkpoint-dir checkpoints20_v4 \
  --fold-parallel 2 --fold-worker-threads 4 --fold-worker-num-workers 4

# Final all-speaker deployment model
.venv/bin/python train_custom.py \
  --train-all --epochs 20 --batch-size 32 --num-workers 4 --threads 4 \
  --lr 0.02 --bf16 --val-mode speaker --val-fraction 0.10 \
  --negative-fraction 0.05 --seed 42 --tau 1.0 \
  --warm-start checkpoints20_v3/final_all.pt --warm-start-lr-scale 0.25 \
  --calibrate-temperature \
  --class-oversample '11_Stop movement=4' \
  --class-oversample '01_Trigger photo=2' \
  --class-oversample '08_Zoom out=2' \
  --pitch-prob 0.3 --pitch-semitones-min -1.5 --pitch-semitones-max 1.5 \
  --vtlp-prob 0.2 --vtlp-alpha-min 0.95 --vtlp-alpha-max 1.05 \
  --rir-prob 0.15 --rir-rt60-min 0.1 --rir-rt60-max 0.4 \
  --rir-wet-min 0.05 --rir-wet-max 0.2 \
  --eq-prob 0.2 --eq-tilt-min -1.5 --eq-tilt-max 1.5 \
  --results-dir results20_v4 --checkpoint-dir checkpoints20_v4

# Export ONNX + TFLite + manifest + copy evaluation artifacts
.venv/bin/python export_models.py \
  --checkpoint checkpoints20_v4/final_all.pt \
  --results-dir results20_v4 --output-dir exports20_v4 \
  --onnx-name bcresnet20_v4.onnx --tflite-name bcresnet20_v4.tflite
```

The recorded fold/control commands and specs are preserved in
`results20_v4/commands.txt`, `results20_v4/final_experiment_spec.json`, and
`results20_v4/experiments/`. All WAV decoding uses `soundfile`;
`torchaudio.load()` is never used.
