# BC-ResNet-20 export and inference contract (NeuroClutch)

This document describes the **20-class** German keyword-spotting model and
the exact deployment contract for the NeuroClutch Flutter/Android app
(`/home/felix/Documents/Wearables/OpenEarable_App/open_wearable`, under
`lib/apps/neuroclutch/`). The Flutter app was **not** modified by this work.

The 20-class model keeps the 19 German commands at indices `0..18` unchanged
and adds index `19` = **`20_No_Command`** (silence / background noise /
no-command). The preserved 19-class baseline remains untouched in `results/`,
`checkpoints/`, `exports/`, and root `EXPORT.md`.

## Artifacts

All new deployment artifacts are in `exports20/`:

| File | Description |
|---|---|
| `bcresnet20.tflite` | Primary Android artifact: TFLite/LiteRT float32, fixed-op log-mel frontend embedded |
| `bcresnet20.onnx` | Canonical verified ONNX artifact (opset 17), identical input/output contract |
| `labels.json` | JSON object mapping `"0"`..`"19"` to labels; `"19": "20_No_Command"` |
| `export_manifest.json` | Tensor shapes/dtypes, mel parameters, parity results, threshold policy, model metadata |
| `metrics.json` | Full LOSO metrics, negative metrics/splits, threshold sweep, baseline comparison |
| `confusion_matrix.csv`, `confusion_matrix.png` | 20x20 LOSO confusion matrix (rows = true, columns = predicted) |
| `confusion_matrix_commands.csv/png` | 19-command-only confusion matrix (class-19 predictions omitted from columns) |
| `EXPORT.md` | This document |
| `onnx2tf.log` | Conversion log for the ONNX -> TFLite step |

Training/evaluation artifacts are in `results20/` and `checkpoints20/`:

- `results20/out_of_fold_predictions.csv`: OOF command and fixed held-out negative rows with `prob_0`..`prob_19`.
- `results20/metrics.json`, `labels.json`, `confusion_matrix*.csv/png`, `folds/fold_<speaker>.json`.
- `results20/dataset_validation.json`, `negative_pool.json`, `negative_split.csv`, `background_command_screen.json`, `pilot_comparison.json`, `final_train_summary.json`.
- `checkpoints20/fold_<speaker>.pt` (11 LOSO fold models) and `checkpoints20/final_all.pt` (deployment model, all 11 speakers). All record `num_classes=20` and all 20 labels.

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

Class index mapping (also in `exports20/labels.json`):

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

- **Recommended threshold: `0.47`**, tuned on LOSO out-of-fold predictions and stored in `export_manifest.json` (`confidence_threshold.recommended`) and `metrics.json` (`recommended_threshold`).
- Selection rule: Lowest threshold with accepted-command accuracy >= target, command coverage >= 25% and held-out negative FAR <= 1%; if target is unreachable, relax the accepted-command accuracy target to the best achievable under the coverage and FAR constraints. This mirrors the 19-class baseline threshold policy and adds an explicit FAR ceiling. Class-19 argmax always rejects; command predictions are accepted only if top-1 softmax probability >= threshold.
- At threshold `0.47`: command coverage 54.0%, accepted-command accuracy 75.48%, overall thresholded command accuracy 40.76%, held-out negative rejection 100.00% (FAR 0.00%).
- The threshold is a **runtime policy parameter**, not baked into the model. Adjust it without re-exporting; keep the class-19 hard reject rule independent of the threshold.
- The threshold is not an OOV speech detector: no OOV speech corpus exists in this dataset.

Example CLI (top-3 + decision, JSON optional):

```bash
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20/bcresnet20.onnx --json
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports20/bcresnet20.tflite --threshold 0.47
# 19-class baseline still supported via auto-detection:
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports/bcresnet19.onnx
```

## Negative data, split, and training configuration

- Real background source: `data/NeuroOP_Geräusche_echt_241111.m4a`, decoded **once** via GStreamer (`gst-launch-1.0`, qtdemux/avdec_aac/audioconvert/audioresample/wavenc) to cached 16 kHz mono PCM16 WAV. Training/inference read only cached PCM16 WAVs with `soundfile`; `torchaudio.load()` is never used.
- Cached non-overlapping 3.0 s windows: **1345** windows (48,000 samples each), median raw RMS **-31.30 dBFS** (range -36.73 to -23.68 dBFS).
- Deterministic SHA-256 hash-ranked split fixed across all LOSO folds: **941 / 134 / 270** real windows for train / val / held-out eval (~70/10/20), fully disjoint. Held-out eval and val noise are never used for training (including command background augmentation).
- Class-19 mix: 55% real background / 45% deterministic synthetic white+pink Gaussian noise across RMS levels -75,-70,-65,-60,-55,-50,-45,-40,-35 dBFS. Pool sizes: train 1711 (941 real + 770 synth), val 244 (134 + 110), eval 491 (270 + 221); all synthetic clips are deterministic and eval clips are fixed across folds.
- Real-noise gain: configurable -30..0 dB. Training real-noise draws use deterministic per-(seed, epoch, item) random gain; validation/held-out draws use a fixed deterministic per-window gain.
- Command-class augmentation includes a moderate background/synthetic mix (`bg_aug_prob=0.25`, SNR 5-20 dB, 75% real / 25% synthetic) drawn **only from the train noise pool**, to avoid the "any noise = class 19" shortcut.
- Training negative quota: `--negative-fraction 0.05` (5% class-19 samples; effective 63 negatives per epoch alongside all command classes), deterministic per-epoch rotation covering real/synthetic pools and all 19 command classes every epoch. A one-fold 20-epoch pilot compared 0.05 and 0.10 and selected 0.05 as the close-tradeoff/anti-forgetting default; `--warm-start` from the 19-class checkpoint was available but **not used**.
- Background command-phrase screen: conservative 11-model 19-class LOSO baseline ensemble required >=9/11 models agreeing with mean softmax >=0.90 to exclude a window. **0 of 1345 windows were flagged** (max mean command prob 0.643); see `results20/background_command_screen.json`. This is a classifier screen, not speech recognition/transcription; no windows were excluded. Quiet non-command voices, if present, remain part of the real-background class; any potential spoken command phrases cannot be fully ruled out without a transcript.
- LOSO validation/selection: deterministic 10% hash split of training speakers + fixed validation noise; balanced checkpoint score = 0.40 * command accuracy + 0.30 * command macro F1 + 0.30 * negative rejection. Held-out speaker commands and the fixed held-out noise pool are never used for training or selection.

## Verification and parity

Numeric parity was checked on **64 deterministic held-out samples** (48 validation-bucket command WAVs + 16 held-out negative clips: 8 real_bg, 8 synthetic), normalized PCM16/32768 and decoded with `soundfile`:

| Check | Max abs error | Mean abs error | Top-1 agreement |
|---|---:|---:|---:|
| Export log-mel vs `utils.LogMel` | 4.205704e-04 | 7.833998e-07 | - |
| Export wrapper vs raw PyTorch (logits) | 1.430511e-05 | 1.218584e-06 | 1.000 |
| ONNX (onnxruntime) vs PyTorch export wrapper | 5.245209e-06 | 6.508038e-07 | 1.000 |
| ONNX vs raw PyTorch model | 1.525879e-05 | 1.242511e-06 | 1.000 |
| TFLite (LiteRT/TFLite) vs ONNX | 8.106232e-06 | 9.010635e-07 | 1.000 |
| TFLite vs PyTorch export wrapper | 8.106232e-06 | 7.789322e-07 | 1.000 |

- ONNX opset: **17** (`ai.onnx`); verified with onnxruntime CPUExecutionProvider.
- TFLite status: **ok**; converter `onnx2tf (flatbuffer_direct, float32)` with `onnx2tf -kat audio`; input name `audio`, shape `[1, 1, 48000]`, float32; output name `logits`, shape `[1, 20]`, float32.
- Model sizes: `bcresnet20.onnx` 1159.0 KiB, `bcresnet20.tflite` 1153.0 KiB.
- Fixed-op frontend, Conv+BN folding, and lowered SubSpectralNorm are used for export; no Flutter/app files were modified.

## LOSO evaluation summary

Full 11-speaker leave-one-speaker-out evaluation (80 epochs, batch 32, AdamW lr 0.02, weight decay 0.01, label smoothing 0.05, warmup 2, cosine LR, tau 1.0, CPU bf16, seed 42), plus fixed held-out negative evaluation:

- Evaluated: 1450 command clips (1450) + 491 held-out negative clips = 1941 samples. Each fixed held-out negative item is assigned to exactly one OOF fold by deterministic hash for OOF aggregation; per-fold negative metrics are also reported over the full held-out pool.
- **20-class overall accuracy: 67.90%**, 20-class macro F1 **0.5861** (includes class 19; not directly comparable to the 19-class baseline).
- **19-command-only raw accuracy: 57.17%**; closed-set accuracy (excluding class-19-predicted commands) 57.37%; **command macro F1 0.5650**. Only 5/1450 (0.34%) commands were rejected by class-19 argmax.
- At recommended threshold **0.47**: command coverage 54.0%, accepted-command accuracy 75.48%, thresholded command accuracy 40.76%, thresholded command macro F1 0.5062; command rejections total 667/1450 (46.0%: 5 class-19 argmax + 662 below threshold).
- **Held-out negative rejection raw argmax: 99.59%**, **FAR 0.41%** (489/491 rejected; 2 false accepts). Breakdown: real_bg 99.26% / FAR 0.74% (268/270); white 100.00% / FAR 0.00%; pink 100.00% / FAR 0.00%.
- **Held-out negative rejection at threshold 0.47: 100.00%**, **FAR 0.00%** across real_bg, white, and pink.

### Comparison to preserved 19-class baseline

| Model | Count / threshold | Overall accuracy | Macro F1 | Notes |
|---|---|---:|---:|---|
| 19-class baseline (`results/metrics.json`) | 1,450 commands; threshold 0.59 | 48.28% | 0.4806 | 19 commands only, no rejection class |
| 20-class command-only (raw) | 1,450 commands; class-19 argmax rejects | 57.17% | 0.5650 | delta vs baseline: +8.90 pp accuracy, +0.0844 macro F1 |
| 20-class command-only (threshold 0.47) | 1,450 commands | 40.76% | 0.5062 | threshold trades coverage for accepted-command accuracy |

The 20-class overall accuracy includes held-out negatives, so compare command-only metrics and negative rejection/FAR. The comparison is not perfectly apples-to-apples: the 20-class model was trained with an extra rejection class, background augmentation, and a different threshold policy; baseline artifacts in `results/`, `checkpoints/`, and `exports/` are unchanged.

### Per-speaker command accuracy (LOSO)

| Speaker | Raw accuracy | Thresholded accuracy | Thresholded coverage | Accuracy on accepted |
|---|---:|---:|---:|---:|
| `a10og` | 46.97% | 26.52% | 39.4% | 67.31% |
| `c12zc` | 73.28% | 62.60% | 77.1% | 81.19% |
| `e06ar` | 68.94% | 55.30% | 69.7% | 79.35% |
| `i08uu` | 56.06% | 41.67% | 54.5% | 76.39% |
| `l04ac` | 70.45% | 54.55% | 65.9% | 82.76% |
| `l11it` | 64.89% | 51.91% | 67.9% | 76.40% |
| `o08ea` | 42.42% | 21.97% | 34.1% | 64.44% |
| `r09aa` | 37.88% | 21.97% | 37.1% | 59.18% |
| `r10uo` | 44.70% | 28.79% | 43.9% | 65.52% |
| `u07ua` | 64.39% | 43.94% | 56.1% | 78.38% |
| `v01na` | 59.09% | 39.39% | 48.5% | 81.25% |

### Per-command metrics (19 commands, LOSO)

| # | Command | Support | Precision | Recall | F1 | Thresholded recall |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `01_Trigger photo` | 66 | 0.3433 | 0.3485 | 0.3459 | 0.1364 |
| 1 | `02_Autofocus` | 77 | 0.5065 | 0.5065 | 0.5065 | 0.3506 |
| 2 | `03_Move right` | 66 | 0.7377 | 0.6818 | 0.7087 | 0.4545 |
| 3 | `04_Move left` | 66 | 0.7206 | 0.7424 | 0.7313 | 0.4394 |
| 4 | `05_Move forward` | 87 | 0.6122 | 0.6897 | 0.6486 | 0.5402 |
| 5 | `06_Move backward` | 88 | 0.4274 | 0.5682 | 0.4878 | 0.3636 |
| 6 | `07_Zoom in` | 87 | 0.5370 | 0.6667 | 0.5949 | 0.5517 |
| 7 | `08_Zoom out` | 55 | 0.5208 | 0.4545 | 0.4854 | 0.2727 |
| 8 | `09_Focus in` | 77 | 0.5893 | 0.4286 | 0.4962 | 0.2857 |
| 9 | `10_Focus out` | 66 | 0.5625 | 0.5455 | 0.5538 | 0.4394 |
| 10 | `11_Stop movement` | 22 | 0.4444 | 0.3636 | 0.4000 | 0.1364 |
| 11 | `12_Reduce illumination` | 88 | 0.5253 | 0.5909 | 0.5561 | 0.3295 |
| 12 | `13_Increase illumination` | 88 | 0.5155 | 0.5682 | 0.5405 | 0.3750 |
| 13 | `14_Illumination on` | 77 | 0.6479 | 0.5974 | 0.6216 | 0.4545 |
| 14 | `15_Illumination off` | 77 | 0.6769 | 0.5714 | 0.6197 | 0.3896 |
| 15 | `16_Fluorescence on` | 99 | 0.6556 | 0.5960 | 0.6243 | 0.4545 |
| 16 | `17_Fluorescence off` | 77 | 0.7097 | 0.5714 | 0.6331 | 0.4675 |
| 17 | `18_Video on` | 99 | 0.6543 | 0.5354 | 0.5889 | 0.4646 |
| 18 | `19_Video off` | 88 | 0.5612 | 0.6250 | 0.5914 | 0.5227 |

### Rare-class warning

- **`11_Stop movement` (index 10) has only 22 clips.** Raw recall 36.36%, precision 44.44%, F1 0.4000 (baseline recall 22.73%); thresholded recall 13.64%. Treat this class as under-represented and collect more variants before relying on it.

### Threshold sweep (OOF)

| Threshold | Command coverage | Accuracy on accepted | Thresholded command accuracy | Negative rejection | Negative FAR |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 99.7% | 57.37% | 57.17% | 99.59% | 0.41% |
| 0.30 | 83.8% | 63.21% | 52.97% | 99.59% | 0.41% |
| 0.40 | 65.4% | 71.84% | 46.97% | 100.00% | 0.00% |
| 0.50 | 49.7% | 76.94% | 38.21% | 100.00% | 0.00% |
| 0.60 | 36.2% | 82.29% | 29.79% | 100.00% | 0.00% |
| 0.70 | 24.7% | 87.71% | 21.66% | 100.00% | 0.00% |
| 0.80 | 15.0% | 94.01% | 14.07% | 100.00% | 0.00% |
| 0.90 | 6.8% | 96.97% | 6.62% | 100.00% | 0.00% |
| 0.95 | 3.0% | 97.67% | 2.90% | 100.00% | 0.00% |

The full 0.01-step sweep is in `exports20/metrics.json` under `threshold_analysis`.

### One-fold pilot

| Negative fraction | Command-only accuracy | Command macro F1 | Negative rejection raw | Negative FAR raw |
|---:|---:|---:|---:|---:|
| 0.05 | 24.43% | 0.1604 | 98.98% | 1.02% |
| 0.10 | 29.01% | 0.1957 | 99.80% | 0.20% |

Selected: **0.05**. Both 20-epoch pilot runs showed no command-accuracy collapse and very high held-out negative rejection (98.98% / 99.80% raw; FAR 1.02% / 0.20%). The 0.10 run was marginally higher on command-only accuracy (29.0% vs 24.4%) and macro F1 (0.196 vs 0.160) at this early epoch, but the difference is small on one 131-sample fold and 0.10 also adds more optimizer steps per epoch. Following the anti-forgetting default and the instruction to default to 0.05 when results are close, 0.05 was selected for the full run. Warm-start from the 19-class checkpoint was therefore not needed (it remains available via --warm-start).

### Background command-phrase screen

- Method: 11 preserved 19-class LOSO fold models; window flagged only if >=min_agree models predict the same command and mean softmax probability >= min_avg_prob. This is a conservative command-phrase screen, not speech recognition/transcription.
- Result: 0/1345 windows flagged; max average command probability 0.6434; median 0.2623. Excluded windows: [].
- Note: No automatic screen can prove the absence of all spoken command phrases. The recording was treated as an environmental-noise recording; any quiet non-command background voices, if present, remain part of the real-background class.

## Flutter / Android integration requirements

The existing app still references **`bcresnet19`** / 19-class assets and threshold 0.59. The maintainer must wire the 20-class model; this pipeline did not edit the Flutter app.

1. **Assets:** bundle `exports20/bcresnet20.tflite` (primary CPU float32 artifact) and `exports20/labels.json` (20 entries, `"19": "20_No_Command"`), or `bcresnet20.onnx` if using the ONNX path. Keep the exported files unmodified; do not reuse the 19-class labels file.
2. **Output handling:** the graph returns **`[1, 20]` raw logits**. Compute softmax over **20** values (subtract max first). Do not assume 19 outputs or reuse 19-class argmax/index mappings. `labels.json` index 19 is `20_No_Command`.
3. **Dispatch rule:** if argmax index is **19**, return `rejected_no_command` / silence / background / no-command and **never dispatch an action**, regardless of threshold. If argmax is a command index `0..18`, dispatch only when top-1 probability >= threshold. Otherwise return `uncertain` / ask the user to repeat and never dispatch. Class 19 must never map to an action. Top-3 probabilities can be logged/displayed, but only an accepted command dispatches.
4. **Runtime-configurable threshold:** read the tuned default from `export_manifest.json` (`confidence_threshold.recommended` = **0.47**), but keep it a runtime policy setting (Dart constant/config/UI) so it can be changed without re-exporting the model. Keep class-19 hard rejection independent of the threshold. `predict_wav.py --json` implements this exact policy.
5. **Input buffer checklist:** exactly 48,000 mono 16 kHz samples (3.000 s); PCM16 little-endian pairs converted with `short_le / 32768.0f` (not 32767); no AGC/normalization that changes absolute scale; zero-pad shorter buffers / truncate longer buffers to 48,000 samples; shape `[1, 1, 48000]` float32; run inference off the Android UI thread.
6. **Recommended native path:** keep the existing Kotlin MethodChannel + LiteRT/TFLite float32 AAR path, e.g. load the asset once and expose a method returning `{accepted, decision, index, command, confidence, top3}` where `decision` distinguishes `accepted`, `rejected_no_command`, and `uncertain`. Only call `NeuroClutchController.submitUtterance` / action dispatch when `accepted == true` and `index != 19`. The app's existing `MainActivity.kt` MethodChannel conventions and capture buffer can be reused; the app currently references `bcresnet19`, so asset names and 19-class parsing must be updated by the maintainer.
7. **Optional Dart path:** `tflite_flutter` can load the same `bcresnet20.tflite`, copy 48,000 floats into `[1, 1, 48000]`, read `[1, 20]` logits, and apply the same softmax/class-19/threshold policy in Dart.

## Limitations

- **No out-of-vocabulary (OOV) speech corpus.** The model was **not** trained on non-command speech. Unknown speech rejection relies solely on the confidence threshold (and class 19 will not see unknown speech as a dedicated training class). If an unknown utterance makes a command look confident, it can be falsely accepted.
- **One real background recording only** (`NeuroOP_Geräusche_echt_241111.m4a`, ~67 min). Train/val/eval windows are disjoint time segments of the same recording/environment, not independent devices or operating rooms.
- **Synthetic white/pink noise is not a substitute for real device/OR acoustic conditions** (electrical noise, alarms, room reverberation, other equipment, speech babble, etc.). Real-device and operating-room data should be collected and evaluated before deployment.
- **Background transcript/speech unknown.** The command-phrase screen uses the 19-class baseline classifier, not automatic speech recognition; it cannot prove the absence of all command phrases or other speech. 0 windows were flagged/excluded, and quiet non-command voices may remain in real_bg.
- **Limited speakers and variants:** 11 speakers, 1,450 command clips; minority classes are small (especially `11_Stop movement`, 22 clips). Per-speaker accuracy varies widely (raw ~37.9%-73.3%).
- **Threshold tradeoff:** recommended threshold 0.47 yields 54.0% command coverage with 75.48% accuracy on accepted commands on OOF; 46% of commands (including 0.34% rejected by class-19 argmax and the rest below threshold) are reported uncertain/rejected. Lowering the threshold increases coverage but also false accepts/errors; raw negative FAR is 0.41% and thresholded negative FAR is 0% on the fixed held-out noise pool, but unknown speech is untested.
- **Overall 20-class accuracy is not comparable to the 19-class baseline:** it mixes 1,450 commands and 491 held-out negatives with a new class-19 objective; use command-only metrics and negative rejection/FAR alongside it.

## Reproduce / re-export

```bash
# one-time GStreamer M4A decode + cached 16 kHz mono PCM16 3 s windows
.venv/bin/python negative_data.py --prepare
# screen cached windows for command phrases with preserved 19-class fold models
.venv/bin/python screen_background.py --apply --json-out results20/background_command_screen.json
# fast smoke test using real + synthetic negatives
.venv/bin/python train_custom.py --smoke-test
# pilot (negative fractions 0.05 and 0.10)
.venv/bin/python train_custom.py --speaker c12zc --epochs 20 --batch-size 32 --num-workers 4 --threads 4 --lr 0.02 --bf16 --negative-fraction 0.05 --results-dir results20/pilot_neg005 --checkpoint-dir results20/pilot_neg005/checkpoints
.venv/bin/python train_custom.py --speaker c12zc --epochs 20 --batch-size 32 --num-workers 4 --threads 4 --lr 0.02 --bf16 --negative-fraction 0.10 --results-dir results20/pilot_neg010 --checkpoint-dir results20/pilot_neg010/checkpoints
# full 11-fold LOSO (80 epochs)
.venv/bin/python train_custom.py --epochs 80 --batch-size 32 --num-workers 4 --threads 4 --lr 0.02 --bf16 --negative-fraction 0.05 --seed 42 --tau 1.0
# final all-speaker deployment model
.venv/bin/python train_custom.py --train-all --epochs 80 --batch-size 32 --num-workers 4 --threads 4 --lr 0.02 --bf16 --negative-fraction 0.05 --seed 42 --tau 1.0
# export ONNX + TFLite + manifest + copy evaluation artifacts
.venv/bin/python export_models.py --checkpoint checkpoints20/final_all.pt --results-dir results20 --output-dir exports20
```

Export dependencies in `.venv`: `onnx`, `onnxruntime`, `onnx2tf`, `tensorflow`, `ai-edge-litert`, `matplotlib`. ONNX uses PyTorch TorchScript exporter at opset 17 checked with `onnxruntime`; TFLite uses `onnx2tf -kat audio` (float32) checked with LiteRT/TFLite. All WAV decoding uses `soundfile`; `torchaudio.load()` is never used.
