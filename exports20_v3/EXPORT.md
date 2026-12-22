# BC-ResNet-20 v3 export and inference contract (NeuroClutch)

This document describes the **20-class v3** German keyword-spotting model and
the exact deployment contract for the NeuroClutch Flutter/Android app
(`/home/felix/Documents/Wearables/OpenEarable_App/open_wearable`, under
`lib/apps/neuroclutch/`). The Flutter app was **not** modified by this work.

The v3 20-class model keeps the 19 German commands at indices `0..18` unchanged
and index `19` = **`20_No_Command`** (silence / background noise / no-command).
It is a **single model**, not an ensemble, teacher, or distillation student.
v3 is a second cosine-cycle continuation (40 epochs, peak LR scaled to 0.25x,
initial checkpoint retained as an epoch-0 selection candidate) of the preserved
v2 20-class models under the same speaker-disjoint protocol and training recipe.
All v3 training/evaluation/export artifacts are new; preserved v2 artifacts in
`results20_v2/`, `checkpoints20_v2/`, and `exports20_v2/` were not modified.

## Artifacts

All new deployment artifacts are in `exports20_v3/`:

| File | Description |
|---|---|
| `bcresnet20_v3.tflite` | Primary Android artifact: TFLite/LiteRT float32, fixed-op log-mel frontend embedded |
| `bcresnet20_v3.onnx` | Canonical verified ONNX artifact (opset 17), identical input/output contract |
| `labels.json` | JSON object mapping `"0"`..`"19"` to labels; `"19": "20_No_Command"` |
| `export_manifest.json` | Tensor shapes/dtypes, mel parameters, parity results, threshold policy, model metadata |
| `metrics.json` | Full LOSO metrics, negative metrics/splits, threshold sweep, calibration, baseline comparison |
| `confusion_matrix.csv`, `confusion_matrix.png` | 20x20 LOSO confusion matrix (rows = true, columns = predicted) |
| `confusion_matrix_commands.csv/png` | 19-command-only confusion matrix (class-19 predictions omitted from columns) |
| `EXPORT.md` | This document |
| `onnx2tf.log` | Conversion log for the ONNX -> TFLite step |

Training/evaluation artifacts are in `results20_v3/` and `checkpoints20_v3/`:

- `results20_v3/out_of_fold_predictions.csv`: OOF command and fixed held-out negative rows with `prob_0`..`prob_19`.
- `results20_v3/metrics.json`, `labels.json`, `confusion_matrix*.csv/png`, `folds/fold_<speaker>.json`, `summary.json`.
- `results20_v3/dataset_validation.json`, `negative_pool.json`, `negative_split.csv`, `final_train_summary.json`, `experiment_spec.json`.
- `results20_v3/STEP1_REPORT.md`: step-1 experiment log, v3-vs-v2 comparison, and step-4 recommendation.
- `results20_v3/experiments/`: completed screening experiments and their compact summaries.
- `checkpoints20_v3/fold_<speaker>.pt` (11 LOSO fold models) and `checkpoints20_v3/final_all.pt` (deployment model, all-speaker continuation). All record `num_classes=20` and all 20 labels.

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

The frontend uses fixed float32 operations (reflect Pad, Slice, Concat, MatMul,
Mul/Add, Transpose, Log) with no custom ops, matching `utils.LogMel` /
torchaudio defaults:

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

Class index mapping (also in `exports20_v3/labels.json`):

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

For a 20-class model the app/inference policy is:

1. Compute softmax over all 20 logits.
2. If `top1 == 19` (`20_No_Command`), **always reject** as silence /
   background noise / no-command, regardless of the threshold. Class 19 must
   **never** dispatch an action.
3. Otherwise `top1` is a command (`0..18`): accept and dispatch it only if
   `confidence >= threshold`; otherwise report uncertain / ask to repeat
   (never dispatch).

- **Recommended threshold: `0.48`**, tuned on LOSO out-of-fold predictions and stored in `export_manifest.json` (`confidence_threshold.recommended`) and `results20_v3/metrics.json` (`recommended_threshold`). `predict_wav.py` auto-detects v3 model paths and reads this v3 threshold.
- Selection rule: Lowest threshold with accepted-command accuracy >= target (75%), command coverage >= 25% and held-out negative FAR <= 1%; if target is unreachable, relax the accepted-command accuracy target to the best achievable under the coverage and FAR constraints. Class-19 argmax always rejects; command predictions are accepted only if top-1 softmax probability >= threshold.
- At threshold `0.48`: command coverage 50.07%, accepted-command accuracy 75.21%, overall thresholded command accuracy 37.66%, thresholded command macro F1 0.4702, held-out negative rejection 100.00% (FAR 0.00%). Command rejections total 724/1450 (49.9%: 17 class-19 argmax + 707 below threshold).
- The threshold is a **runtime policy parameter**, not baked into the model. Adjust it without re-exporting; keep the class-19 hard reject rule independent of the threshold.
- The threshold is not an OOV speech detector: no OOV speech corpus exists in this dataset.
- **Temperature calibration (inner validation only):** `--calibrate-temperature` fitted one scalar temperature per LOSO fold on the speaker-disjoint inner-validation commands + fixed validation noise pool (fold temperatures 0.67-0.87; final all-speaker model T = 0.847). Calibration is monotonic, so raw argmax metrics are unchanged. Applying per-fold temperatures and the separately tuned calibrated threshold `0.59` gives coverage 49.4%, accepted-command accuracy 75.28%, thresholded command accuracy 37.17%, thresholded macro F1 0.4683, negative rejection 100% - slightly lower thresholded accuracy/F1 than the uncalibrated threshold 0.48. The export therefore ships raw logits and uses the uncalibrated `0.48` runtime policy; no app-side temperature scaling is required.

Example CLI (top-3 + decision, JSON optional):

```bash
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20_v3/bcresnet20_v3.onnx --json
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20_v3/bcresnet20_v3.tflite --threshold 0.48
# v2 remains supported via explicit model path (auto-detects v2 threshold):
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20_v2/bcresnet20_v2.onnx
```

## Negative data, split, and training configuration

- Real background source: `data/NeuroOP_Geräusche_echt_241111.m4a`, decoded **once** via GStreamer (`gst-launch-1.0`, qtdemux/avdec_aac/audioconvert/audioresample/wavenc) to cached 16 kHz mono PCM16 WAV. Training/inference read only cached PCM16 WAVs with `soundfile`; `torchaudio.load()` is never used.
- Cached non-overlapping 3.0 s windows: **1345** windows (48,000 samples each), median raw RMS **-31.30 dBFS** (range -36.73 to -23.68 dBFS).
- Deterministic SHA-256 hash-ranked split fixed across all LOSO folds: **941 / 134 / 270** real windows for train / val / held-out eval (~70/10/20), fully disjoint. Held-out eval and val noise are never used for training (including command background augmentation).
- Class-19 mix: 55% real background / 45% deterministic synthetic white+pink Gaussian noise across RMS levels -75,-70,-65,-60,-55,-50,-45,-40,-35 dBFS. Pool sizes: train 1711 (941 real + 770 synth), val 244 (134 + 110), eval 491 (270 + 221); all synthetic clips are deterministic and eval clips are fixed across folds.
- Real-noise gain: configurable -30..0 dB. Training real-noise draws use deterministic per-(seed, epoch, item) random gain; validation/held-out draws use a fixed deterministic per-window gain.
- Command-class augmentation: unchanged v2 default recipe (`bg_aug_prob=0.25`, SNR 5-20 dB, 75% real / 25% synthetic, train noise pool only; time shift 0.15; gain 0.85-1.15; speed 0.95-1.05; SpecAugment prob 0.25, 1 freq mask param 2, 1 time mask param 10). Extended augmentations and step-1 losses/sampling/EMA/soup/curriculum are disabled by default; `results20_v3/experiments/` documents the screening that rejected them for the final recipe.
- Training negative quota: `--negative-fraction 0.05` (effective 69 negatives per epoch alongside 1318 command samples in the final model; effective fraction 0.0497), deterministic per-epoch rotation covering real/synthetic pools and all 19 command classes every epoch.
- **v3 training protocol:** same inner validation as v2 (`--val-mode speaker --val-fraction 0.10`: one training-pool speaker selected deterministically by SHA-256 ranking is excluded from training/checkpoint selection, plus the fixed validation noise pool). Balanced checkpoint score = 0.40 * command accuracy + 0.30 * command macro F1 + 0.30 * negative rejection. Held-out speaker commands and fixed held-out noise pool are never used for training or selection. Each fold model was warm-started from its corresponding v2 fold checkpoint (`checkpoints20_v2/fold_<speaker>.pt`) and trained for 40 additional epochs (batch 32, AdamW lr 0.02 scaled by 0.25 to 0.005, warmup 2, cosine LR, weight decay 0.01, label smoothing 0.05, tau 1.0, CPU bf16, seed 42, exact v2 execution environment `--threads 4 --num-workers 4`, OpenMP/thread env cleared, 2 fold jobs concurrent). The warm-start initialization is evaluated on inner validation and kept as an epoch-0 candidate, so continuation cannot overwrite a better v2 state (fold `i08uu` kept raw@0, i.e. the original v2 state). All other 10 folds selected epochs 7-31.
- **Final all-speaker deployment model:** warm-started from `checkpoints20_v2/final_all.pt`, same 40-epoch continuation and `--calibrate-temperature`, using the same v2-like speaker-disjoint validation split: validation speaker `i08uu` (132 validation commands plus the fixed validation noise pool), training split 1,318 commands from the other 10 speakers plus 69 negatives per epoch. Best epoch 30, inner-val command accuracy 56.82%, selection score 0.6892. (`final_all.pt` metadata lists all 11 speakers in `trained_speakers`; the actual split used for training/selection is recorded in `results20_v3/final_train_summary.json`: `num_train=1318`, `val_speakers=['i08uu']`.)

## Verification and parity

Numeric parity was checked on **64 deterministic held-out samples** (48 command WAVs from the speaker-disjoint final-validation speaker `i08uu` excluded from final training + 16 held-out negative clips: 8 real_bg, 8 synthetic), normalized PCM16/32768 and decoded with `soundfile`:

| Check | Max abs error | Mean abs error | Top-1 agreement |
|---|---:|---:|---:|
| Export log-mel vs `utils.LogMel` | 2.765656e-05 | 1.907313e-07 | - |
| Export wrapper vs raw PyTorch (logits) | 5.245209e-06 | 8.391918e-07 | 1.000 |
| ONNX (onnxruntime) vs PyTorch export wrapper | 3.814697e-06 | 7.041544e-07 | 1.000 |
| ONNX vs raw PyTorch model | 6.437302e-06 | 9.267562e-07 | 1.000 |
| TFLite (LiteRT/TFLite) vs ONNX | 5.722046e-06 | 8.194667e-07 | 1.000 |
| TFLite vs PyTorch | 5.722046e-06 | 6.816481e-07 | 1.000 |

- ONNX opset: `[['ai.onnx', 17]]`; verified with onnxruntime CPUExecutionProvider.
- TFLite status: **ok**; converter `onnx2tf (flatbuffer_direct, float32)` with `onnx2tf -kat audio`; input `{'name': 'audio', 'shape': [1, 1, 48000], 'dtype': 'float32'}`; output `{'name': 'logits', 'shape': [1, 20], 'dtype': 'float32'}`.
- Model sizes: `bcresnet20_v3.onnx` 1186769 bytes (1159.0 KiB), `bcresnet20_v3.tflite` 1180684 bytes (1153.0 KiB).
- Fixed-op frontend, Conv+BN folding, and lowered SubSpectralNorm are used for export; no Flutter/app files were modified.
- CLI behavior smoke-tested: on a held-out command clip, ONNX/TFLite/PyTorch all predict `18_Video on` with probability 0.74619 and threshold 0.48; a real background window is returned as `rejected_no_command` (class 19, probability 0.593, never dispatch); forcing `--threshold 0.999` returns `uncertain_below_threshold` and `accepted=false`.

## LOSO evaluation summary

Full 11-speaker leave-one-speaker-out evaluation (40 epoch continuation per fold from the corresponding v2 fold checkpoint, batch 32, AdamW base lr 0.02 scaled by 0.25 on warm start, weight decay 0.01, label smoothing 0.05, warmup 2, cosine LR, tau 1.0, CPU bf16, seed 42, `--threads 4 --num-workers 4` with 2 concurrent jobs), plus fixed held-out negative evaluation:

- Evaluated: 1450 command clips + 491 held-out negative clips = 1941 samples. Each fixed held-out negative item is assigned to exactly one OOF fold by deterministic hash for OOF aggregation; per-fold negative metrics are also reported over the full held-out pool.
- **20-class overall accuracy: 64.40%**, 20-class macro F1 **0.5346** (includes class 19; not directly comparable to the 19-class baseline).
- **19-command-only raw accuracy: 52.69%**; closed-set accuracy (excluding class-19-predicted commands) 53.31%; **command macro F1 0.5122**. Only 17/1450 (1.17%) commands were rejected by class-19 argmax.
- At recommended threshold **0.48**: command coverage 50.07%, accepted-command accuracy 75.21%, thresholded command accuracy 37.66%, thresholded command macro F1 0.4702; command rejections total 724/1450 (49.9%: 17 class-19 argmax + 707 below threshold).
- **Held-out negative rejection raw argmax: 98.98%**, **FAR 1.02%** (486/491 rejected; 5 false accepts). Breakdown: real_bg 98.15% / FAR 1.85% (265/270); white 100.00% / FAR 0.00%; pink 100.00% / FAR 0.00%.
- **Held-out negative rejection at threshold 0.48: 100.00%**, **FAR 0.00%** across real_bg, white, pink.

### Comparison to preserved v2 20-class model

| Metric | v2 (`results20_v2/metrics.json`) | v3 (`results20_v3/metrics.json`) | Delta (v3-v2) |
|---|---:|---:|---:|
| 20-class overall accuracy | 62.44% | **64.40%** | +1.96 pp |
| 20-class macro F1 | 0.5125 | **0.5346** | +0.0221 |
| 19-command raw accuracy | 50.07% | **52.69%** | +2.62 pp |
| 19-command raw macro F1 | 0.4891 | **0.5122** | +0.0231 |
| Command class-19 rejections | 22/1450 | **17/1450** | -5 |
| Held-out negative rejection raw / FAR | 98.98% / 1.02% | 98.98% / 1.02% | unchanged |
| Recommended threshold | 0.49 | 0.48 | -0.01 |
| Thresholded command accuracy | 30.69% | **37.66%** | +6.97 pp |
| Thresholded command macro F1 | 0.4010 | **0.4702** | +0.0692 |
| Thresholded command coverage | 40.6% | 50.1% | +9.5 pp |
| Accuracy on accepted commands | 75.68% | 75.21% | -0.47 pp |
| Thresholded negative rejection | 100.00% | 100.00% | unchanged |

**Deployment recommendation:** v3 is the preferred single model to replace v2
on the preserved 20-class contract: it improves raw command accuracy/macro F1
and thresholded command accuracy/F1 with unchanged raw negative rejection and
100% thresholded negative rejection. The improvement is not uniform across
speakers or every class (see per-speaker and rare-class notes below), and v3
is an extra-second-cycle continuation rather than a from-scratch retrain.

### Per-speaker command accuracy (LOSO)

| Speaker | v2 raw accuracy | v3 raw accuracy | Raw delta | v3 thresholded accuracy | v3 thresholded coverage | v3 accuracy on accepted |
|---|---:|---:|---:|---:|---:|---:|
| `a10og` | 37.12% | 34.85% | -2.27 pp | 16.67% | 27.3% | 61.11% |
| `c12zc` | 67.18% | 65.65% | -1.53 pp | 48.09% | 58.0% | 82.89% |
| `e06ar` | 62.12% | 66.67% | +4.55 pp | 55.30% | 67.4% | 82.02% |
| `i08uu` | 51.52% | 51.52% | +0.00 pp | 41.67% | 56.1% | 74.32% |
| `l04ac` | 59.09% | 54.55% | -4.55 pp | 40.15% | 55.3% | 72.60% |
| `l11it` | 60.31% | 63.36% | +3.05 pp | 45.80% | 59.5% | 76.92% |
| `o08ea` | 28.03% | 30.30% | +2.27 pp | 18.18% | 34.8% | 52.17% |
| `r09aa` | 38.64% | 46.97% | +8.33 pp | 25.76% | 34.8% | 73.91% |
| `r10uo` | 29.55% | 36.36% | +6.82 pp | 25.00% | 47.0% | 53.23% |
| `u07ua` | 50.76% | 52.27% | +1.52 pp | 31.82% | 37.9% | 84.00% |
| `v01na` | 66.67% | 77.27% | +10.61 pp | 65.91% | 72.7% | 90.62% |

### Per-command metrics (19 commands, LOSO)

| # | Command | Support | Precision | Recall | F1 | Thresholded recall |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `01_Trigger photo` | 66 | 0.3220 | 0.2879 | 0.3040 | 0.0909 |
| 1 | `02_Autofocus` | 77 | 0.4588 | 0.5065 | 0.4815 | 0.3506 |
| 2 | `03_Move right` | 66 | 0.7000 | 0.5303 | 0.6034 | 0.3485 |
| 3 | `04_Move left` | 66 | 0.5417 | 0.5909 | 0.5652 | 0.3788 |
| 4 | `05_Move forward` | 87 | 0.5741 | 0.7126 | 0.6359 | 0.6207 |
| 5 | `06_Move backward` | 88 | 0.5158 | 0.5568 | 0.5355 | 0.2955 |
| 6 | `07_Zoom in` | 87 | 0.5214 | 0.7011 | 0.5980 | 0.5862 |
| 7 | `08_Zoom out` | 55 | 0.6154 | 0.2909 | 0.3951 | 0.1818 |
| 8 | `09_Focus in` | 77 | 0.6271 | 0.4805 | 0.5441 | 0.3117 |
| 9 | `10_Focus out` | 66 | 0.5574 | 0.5152 | 0.5354 | 0.4394 |
| 10 | `11_Stop movement` | 22 | 0.3571 | 0.2273 | 0.2778 | 0.1364 |
| 11 | `12_Reduce illumination` | 88 | 0.4681 | 0.5000 | 0.4835 | 0.3068 |
| 12 | `13_Increase illumination` | 88 | 0.4783 | 0.5000 | 0.4889 | 0.2727 |
| 13 | `14_Illumination on` | 77 | 0.5493 | 0.5065 | 0.5270 | 0.3377 |
| 14 | `15_Illumination off` | 77 | 0.5312 | 0.4416 | 0.4823 | 0.3247 |
| 15 | `16_Fluorescence on` | 99 | 0.4865 | 0.5455 | 0.5143 | 0.4444 |
| 16 | `17_Fluorescence off` | 77 | 0.5513 | 0.5584 | 0.5548 | 0.4156 |
| 17 | `18_Video on` | 99 | 0.5583 | 0.6768 | 0.6119 | 0.5758 |
| 18 | `19_Video off` | 88 | 0.7544 | 0.4886 | 0.5931 | 0.3750 |

### Rare-class warning

- **`11_Stop movement` (index 10) has only 22 clips.** Raw recall remains 22.73% (5/22), raw F1 0.2778 (v2 0.3030), thresholded recall improves from 9.09% to 13.64%. Treat this class as under-represented and collect more variants before relying on it.

### Threshold sweep (OOF)

| Threshold | Command coverage | Accuracy on accepted | Thresholded command accuracy | Negative rejection | Negative FAR |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 98.8% | 53.31% | 52.69% | 98.98% | 1.02% |
| 0.20 | 94.9% | 54.72% | 51.93% | 98.98% | 1.02% |
| 0.25 | 89.4% | 56.82% | 50.83% | 99.39% | 0.61% |
| 0.30 | 80.3% | 60.69% | 48.76% | 99.59% | 0.41% |
| 0.35 | 72.3% | 63.65% | 46.00% | 100.00% | 0.00% |
| 0.40 | 63.7% | 67.28% | 42.83% | 100.00% | 0.00% |
| 0.45 | 55.2% | 72.38% | 39.93% | 100.00% | 0.00% |
| **0.48** | **50.1%** | **75.21%** | **37.66%** | **100.00%** | **0.00%** |
| 0.50 | 47.4% | 75.98% | 36.00% | 100.00% | 0.00% |
| 0.55 | 40.9% | 77.74% | 31.79% | 100.00% | 0.00% |
| 0.60 | 34.1% | 79.39% | 27.10% | 100.00% | 0.00% |
| 0.70 | 21.9% | 85.49% | 18.69% | 100.00% | 0.00% |
| 0.80 | 13.2% | 91.15% | 12.07% | 100.00% | 0.00% |
| 0.90 | 5.9% | 92.94% | 5.45% | 100.00% | 0.00% |
| 0.95 | 2.5% | 97.22% | 2.41% | 100.00% | 0.00% |

The full 0.01-step sweep is in `exports20_v3/metrics.json` under `threshold_analysis`. The calibrated alternative is under `calibration`.

## Flutter / Android integration requirements

The existing app still references **`bcresnet19`** / 19-class assets and threshold 0.59. The maintainer must wire the 20-class v3 model (`bcresnet20_v3.tflite` / `.onnx`); this pipeline did not edit the Flutter app. Preserved v2 artifacts remain available for comparison; older 20-class v1 artifacts in `exports20/` use the legacy sample-hash validation protocol.

1. **Assets:** bundle `exports20_v3/bcresnet20_v3.tflite` (primary CPU float32 artifact) and `exports20_v3/labels.json` (20 entries, `"19": "20_No_Command"`), or `bcresnet20_v3.onnx` if using the ONNX path. Keep the exported files unmodified; do not reuse the 19-class labels file.
2. **Output handling:** the graph returns **`[1, 20]` raw logits**. Compute softmax over **20** values (subtract max first). Do not assume 19 outputs or reuse 19-class argmax/index mappings. `labels.json` index 19 is `20_No_Command`.
3. **Dispatch rule:** if argmax index is **19**, return `rejected_no_command` / silence / background / no-command and **never dispatch an action**, regardless of threshold. If argmax is a command index `0..18`, dispatch only when top-1 probability >= threshold. Otherwise return `uncertain` / ask the user to repeat and never dispatch. Class 19 must never map to an action. Top-3 probabilities can be logged/displayed, but only an accepted command dispatches.
4. **Runtime-configurable threshold:** read the tuned default from `export_manifest.json` (`confidence_threshold.recommended` = **0.48**), but keep it a runtime policy setting (Dart constant/config/UI) so it can be changed without re-exporting the model. Keep class-19 hard rejection independent of the threshold. `predict_wav.py --json` implements this exact policy and auto-detects v3 paths for threshold lookup.
5. **Input buffer checklist:** exactly 48,000 mono 16 kHz samples (3.000 s); PCM16 little-endian pairs converted with `short_le / 32768.0f` (not 32767); no AGC/normalization that changes absolute scale; zero-pad shorter buffers / truncate longer buffers to 48,000 samples; shape `[1, 1, 48000]` float32; run inference off the Android UI thread.
6. **Recommended native path:** keep the existing Kotlin MethodChannel + LiteRT/TFLite float32 AAR path, e.g. load the asset once and expose a method returning `{accepted, decision, index, command, confidence, top3}` where `decision` distinguishes `accepted`, `rejected_no_command`, and `uncertain`. Only call `NeuroClutchController.submitUtterance` / action dispatch when `accepted == true` and `index != 19`. The app's existing `MainActivity.kt` MethodChannel conventions and capture buffer can be reused; the app currently references `bcresnet19`, so asset names and 19-class parsing must be updated by the maintainer.
7. **Optional Dart path:** `tflite_flutter` can load the same `bcresnet20_v3.tflite`, copy 48,000 floats into `[1, 1, 48000]`, read `[1, 20]` logits, and apply the same softmax/class-19/threshold policy in Dart.

## Limitations

- **No out-of-vocabulary (OOV) speech corpus.** The model was **not** trained on non-command speech. Unknown speech rejection relies solely on the confidence threshold (and class 19 will not see unknown speech as a dedicated training class). If an unknown utterance makes a command look confident, it can be falsely accepted.
- **One real background recording only** (`NeuroOP_Geräusche_echt_241111.m4a`, ~67 min). Train/val/eval windows are disjoint time segments of the same recording/environment, not independent devices or operating rooms.
- **Synthetic white/pink noise is not a substitute for real device/OR acoustic conditions** (electrical noise, alarms, room reverberation, other equipment, speech babble, etc.). Real-device and operating-room data should be collected and evaluated before deployment.
- **Background transcript/speech unknown.** The command-phrase screen uses the 19-class baseline classifier, not automatic speech recognition; it cannot prove the absence of all command phrases or other speech. 0 windows were flagged/excluded, and quiet non-command voices may remain in real_bg.
- **Limited speakers and variants:** 11 speakers, 1,450 command clips; minority classes are small (especially `11_Stop movement`, 22 clips). Per-speaker accuracy still varies widely (raw 30.3%-77.3%; v2 28.0%-67.2%).
- **Threshold tradeoff:** recommended threshold 0.48 yields 50.1% command coverage with 75.21% accuracy on accepted commands on OOF; 49.9% of commands are reported uncertain/rejected (class-19 argmax or below threshold). Lowering the threshold increases coverage but also false accepts/errors; raw negative FAR is 1.02%, thresholded negative FAR is 0.00% on the fixed held-out noise pool, but unknown speech is untested.
- **Final model validation split:** the final all-speaker deployment model uses speaker `i08uu` (132 commands) as its speaker-disjoint inner-validation split and trains on 1,318 commands from the other 10 speakers; `i08uu` is therefore not in the final model's training set. This mirrors v2's final training protocol.
- **Continuation caveat:** v3 warm-starts from v2 checkpoints and trains a second cosine cycle; it is not a from-scratch retrain, and the measured gain includes the benefit of additional training. Multi-seed / variance replicates were not run due CPU budget; step-4 ensemble/distillation is untested here.
- **Overall 20-class accuracy is not comparable to the 19-class baseline:** it mixes 1,450 commands and 491 held-out negatives with a new class-19 objective; use command-only metrics and negative rejection/FAR alongside it.

## Reproduce / re-export

```bash
# one-time GStreamer M4A decode + cached 16 kHz mono PCM16 3 s windows
.venv/bin/python negative_data.py --prepare

# fast smoke test using real + synthetic negatives
.venv/bin/python train_custom.py --smoke-test

# Full 11-fold v3 LOSO continuation from the preserved v2 fold checkpoints
# (--warm-start-dir resolves checkpoints20_v2/fold_<heldout_speaker>.pt per fold;
# run from repo root with the exact v2 execution environment).
.venv/bin/python train_custom.py \
  --folds a10og,c12zc,e06ar,i08uu,l04ac,l11it,o08ea,r09aa,r10uo,u07ua,v01na \
  --epochs 40 --batch-size 32 --num-workers 4 --threads 4 \
  --lr 0.02 --bf16 --val-mode speaker --val-fraction 0.10 \
  --negative-fraction 0.05 --seed 42 --tau 1.0 \
  --warm-start-dir checkpoints20_v2 --warm-start-lr-scale 0.25 \
  --calibrate-temperature \
  --results-dir results20_v3 --checkpoint-dir checkpoints20_v3

# Final all-speaker deployment model (same split/selection protocol as v2)
.venv/bin/python train_custom.py \
  --train-all --epochs 40 --batch-size 32 --num-workers 4 --threads 4 \
  --lr 0.02 --bf16 --val-mode speaker --val-fraction 0.10 \
  --negative-fraction 0.05 --seed 42 --tau 1.0 \
  --warm-start checkpoints20_v2/final_all.pt --warm-start-lr-scale 0.25 \
  --calibrate-temperature \
  --results-dir results20_v3 --checkpoint-dir checkpoints20_v3

# Export ONNX + TFLite + manifest + copy evaluation artifacts
.venv/bin/python export_models.py \
  --checkpoint checkpoints20_v3/final_all.pt \
  --results-dir results20_v3 --output-dir exports20_v3 \
  --onnx-name bcresnet20_v3.onnx --tflite-name bcresnet20_v3.tflite
```

The actual fold commands used in the recorded run (with per-fold warm-start
overrides and concurrent worker settings) are preserved in
`results20_v3/commands.txt` and `results20_v3/experiment_spec.json`.
Export dependencies in `.venv`: `onnx`, `onnxruntime`, `onnx2tf`,
`tensorflow`, `ai-edge-litert`, `matplotlib`. ONNX uses the PyTorch TorchScript
exporter at opset 17 checked with `onnxruntime`; TFLite uses `onnx2tf -kat
audio` (float32) checked with LiteRT/TFLite. All WAV decoding uses `soundfile`;
`torchaudio.load()` is never used.
