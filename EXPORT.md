# BC-ResNet-19 export and inference contract (NeuroClutch)

> **20-class extension:** The current 20-class v2 model (`20_No_Command` at
> index 19, speaker-disjoint validation) and its deployment contract are
> documented in **`exports20_v2/EXPORT.md`**. Current training/LOSO artifacts
> live in `results20_v2/`, `checkpoints20_v2/`, and `exports20_v2/`
> (`bcresnet20_v2.onnx` / `bcresnet20_v2.tflite`). The legacy 20-class v1
> artifacts remain preserved in `results20/`, `checkpoints20/`, `exports20/`
> (`exports20/EXPORT.md`). The original 19-class baseline artifacts documented
> below remain preserved untouched in `results/`, `checkpoints/`, and
> `exports/`.

This document describes the trained German 19-command keyword-spotting model and
the exact contract for integrating it into the NeuroClutch Flutter/Android app
(`/home/felix/Documents/Wearables/OpenEarable_App/open_wearable`, under
`lib/apps/neuroclutch/`).  The Flutter app was **not** modified by this pipeline.

## Artifacts

All deployment artifacts are in `exports/`:

| File | Description |
|---|---|
| `bcresnet19.tflite` | Primary Android artifact: TFLite/LiteRT float32, log-mel frontend embedded |
| `bcresnet19.onnx` | Canonical verified ONNX artifact (opset 17), identical input/output contract |
| `labels.json` | JSON object mapping string class indices `"0"`..`"18"` to command folder names |
| `export_manifest.json` | Tensor shapes/dtypes, mel parameters, parity results, threshold, model metadata |
| `metrics.json` | LOSO out-of-fold metrics, per-speaker/per-command results, threshold tuning |
| `confusion_matrix.csv`, `confusion_matrix.png` | LOSO confusion matrix (rows = true, columns = predicted) |
| `onnx2tf.log` | Conversion log for the ONNX -> TFLite step |

Training/evaluation artifacts live in `results/` and `checkpoints/`:

- `results/out_of_fold_predictions.csv`: one row per sample with true/predicted
  command, confidence, and `prob_0`..`prob_18` from the 11 LOSO folds.
- `results/confusion_matrix.csv/png`, `results/metrics.json`,
  `results/labels.json`, `results/dataset_validation.json`.
- `checkpoints/fold_<speaker>.pt`: best validation checkpoint for each LOSO fold.
- `checkpoints/final_all.pt`: final model trained on all 11 speakers (used for
  the deployment export).

## Input contract

| Property | Value |
|---|---|
| Tensor name | `audio` |
| Shape | `[1, 1, 48000]` (batch, channel, samples) — fixed batch 1 |
| Dtype | `float32` |
| Audio format | Mono, 16 kHz, 3.000 s, PCM16 source |
| Normalization | `int16_sample / 32768.0` (range `[-1.0, 1.0)`) |
| Ordering | sample-major time sequence `[0 .. 47999]`, no transpose |

Feed the raw 3.0 s window directly; **do not** compute an STFT or mel
spectrogram in Dart/Kotlin.  The exported graph contains the complete frontend.
If the captured buffer is shorter than 48,000 samples, zero-pad at the end; if
longer, take the first 48,000 samples (the app's double-click window is already
3.0 s = 48,000 samples at 16 kHz).

### Embedded log-mel frontend

The frontend is implemented with fixed float32 operations (reflect Pad, Slice,
Concat, MatMul, Mul/Add, Transpose, Log) so it converts to ONNX and TFLite with
no custom ops.  It matches `utils.LogMel` / torchaudio defaults:

- `sample_rate = 16000`
- `n_fft = 512`, `win_length = 480`, `hop_length = 160`
- `n_mels = 40`, `power = 2.0`
- Hann window (`torch.hann_window(480)`), centered in the 512-sample FFT frame
- `center = True`, reflect padding
- HTK mel scale, `f_min = 0`, `f_max = 8000`
- `log(mel_power + 1e-6)` (natural log)
- resulting feature tensor inside the graph: `[1, 1, 40, 301]`

## Output contract

| Property | Value |
|---|---|
| Tensor name | `logits` |
| Shape | `[1, 19]` |
| Dtype | `float32` |
| Activation | **Raw logits** (no softmax in the graph) |

Class index mapping (also in `exports/labels.json`):

| Index | Command | Index | Command |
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
| 9 | `10_Focus out` | | |

There is **no rejection/unknown class**; the model is a 19-class classifier.
Compute softmax on the 19 logits (subtract max for numerical stability):

```
p = exp(logits - max(logits)); p = p / sum(p)
top1 = argmax(p)
confidence = max(p)
```

## Confidence threshold behavior

- The threshold is applied to the **top-1 softmax probability**, not to the
  logit.
- If `confidence >= threshold`: accept `top1` and dispatch that command.
- If `confidence < threshold`: report the clip as uncertain / do not trigger a
  command (the app can show "not recognized" or allow retry).  Top-3
  probabilities are still useful for diagnostics/logging.
- The recommended threshold is tuned on LOSO out-of-fold predictions and stored
  in `exports/export_manifest.json` (`confidence_threshold.recommended`) and
  `exports/metrics.json` (`recommended_threshold`).  It is currently
  **0.59** (see `metrics.json` `threshold_analysis` for the
  full coverage/accuracy curve and values at 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9).
- The threshold is a runtime policy parameter; the model itself always returns
  19 logits.  It can be tuned in the app without re-exporting the model.

Example CLI check (top-3 + threshold):

```bash
.venv/bin/python predict_wav.py --wav path/to/clip.wav --threshold 0.6
# or use the tuned value automatically from exports/export_manifest.json:
.venv/bin/python predict_wav.py --wav path/to/clip.wav --model exports/bcresnet19.onnx
```

## Verification results

All 3 s WAVs were decoded with `soundfile` and normalized as PCM16 / 32768.0.
Numeric parity was checked on a deterministic held-out validation bucket (not
used for training) of 48 WAVs:

| Check | Max abs error | Mean abs error | Top-1 agreement |
|---|---:|---:|---:|
| Export log-mel vs `utils.LogMel` | 4.206e-04 | 9.845e-07 | — |
| Export wrapper vs raw PyTorch (logits) | 1.955e-05 | 2.575e-06 | 1.000 |
| ONNX (onnxruntime) vs PyTorch export wrapper | 5.245e-06 | 8.009e-07 | 1.000 |
| TFLite (LiteRT/TFLite interpreter) vs ONNX | 1.049e-05 | 1.295e-06 | 1.000 |

TFLite validation: **passed** with LiteRT/TFLite interpreter (input `[1, 1, 48000]` float32, output `[1, 19]` float32).

Model size: `bcresnet19.onnx` 1158.8 KiB, `bcresnet19.tflite` 1152.9 KiB.

## LOSO evaluation summary

Full 11-speaker leave-one-speaker-out evaluation (no random splits):

- Held-out speaker accuracy is evaluated for every speaker; each fold trains on
  the remaining 10 speakers.
- Overall LOSO accuracy: **48.28%** (1450 samples across 11 speakers)
- Macro F1: **0.4806**
- Per-speaker accuracy and per-command precision/recall/F1 are in
  `exports/metrics.json`.

For checkpoint selection inside each fold, a deterministic SHA-256 hash-based
10% validation split of the training speakers is used (no Python random
splits); the held-out speaker is never used for training or model selection.


### Per-speaker LOSO accuracy

| Speaker | Accuracy | Samples |
|---|---:|---:|
| `a10og` | 37.88% | 132 |
| `c12zc` | 57.25% | 131 |
| `e06ar` | 81.06% | 132 |
| `i08uu` | 56.82% | 132 |
| `l04ac` | 58.33% | 132 |
| `l11it` | 59.54% | 131 |
| `o08ea` | 42.42% | 132 |
| `r09aa` | 22.73% | 132 |
| `r10uo` | 45.45% | 132 |
| `u07ua` | 50.00% | 132 |
| `v01na` | 19.70% | 132 |

## Flutter / Android integration

Recommended path: **Kotlin MethodChannel + official TFLite/LiteRT AAR**.  The
existing app already captures mono 16 kHz PCM16 audio for the 3 s window and
already uses `MethodChannel` extensively in
`android/app/src/main/kotlin/com/example/open_wearable/MainActivity.kt`
(package `de.kit.teco.openwearable.fingerbot.maxburzer`), so this avoids adding
a Flutter plugin and lets the PCM16 buffer stay in native memory.

1. Bundle the artifacts as Flutter assets (for example under
   `lib/apps/neuroclutch/assets/models/` declared in `pubspec.yaml`):
   `bcresnet19.tflite` and `labels.json`.  Copy `exports/bcresnet19.tflite` and
   `exports/labels.json` there; keep filenames stable.
2. Add the official TFLite runtime dependency to
   `android/app/build.gradle` (or the version catalog used by the app), e.g.
   `implementation("com.google.ai.edge.litert:litert:2.1.2")` or the official
   `org.tensorflow:tensorflow-lite` AAR.  Prefer the LiteRT/TFLite float32 CPU
   backend first; optionally enable the XNNPACK/NNAPI delegate for speed.
3. In `MainActivity.kt` (or a dedicated Kotlin helper owned by it), load the
   model once from assets (`AssetManager`/`FileInputStream` or Flutter asset
   lookup), create an `Interpreter` with `Float32` input/output, and expose a
   `MethodChannel` method such as `classifyCommand` that receives the captured
   PCM16 buffer (`ShortArray` or `ByteArray`), converts each sample to
   `sample / 32768.0f`, fills a `float[1 * 1 * 48000]` input array, runs
   `interpreter.run(input, output)`, computes softmax over the 19 logits,
   applies the confidence threshold, and returns a map such as:
   `{accepted, index, command, confidence, top3: [{index, command, probability}, ...]}`.
   The existing `MainActivity.kt` shows the exact `MethodChannel` registration
   and error/result conventions to follow; add a channel name such as
   `de.kit.teco.openwearable/neuroclutch_kws`.
4. On the Dart side (`lib/apps/neuroclutch/controller/`), when the 3.0 s window
   closes, send the 48,000 PCM16 samples (mono 16 kHz — the already-captured
   window) to the channel, parse the returned map, and only call
   `NeuroClutchController.submitUtterance` / the microscope action dispatcher if
   `accepted == true`.  Keep threshold configurable in Dart (read the tuned
   default from the manifest or a constant) so threshold policy can be adjusted
   without touching the model.
5. If a pure-Dart path is preferred instead, `tflite_flutter` can load the same
   `bcresnet19.tflite` asset with `Interpreter.fromAsset(...)`, copy the 48,000
   normalized floats into an input tensor shaped `[1, 1, 48000]`, run, read
   `[1, 19]` float logits, and apply softmax/threshold in Dart.  The Kotlin
   MethodChannel path is recommended here because the app already has native
   MethodChannel plumbing and the PCM16 capture buffer is already native.

### Input buffer checklist for the app

- Exactly 48,000 samples at 16 kHz mono (3.000 s).  If the app's recorder
  delivers little-endian PCM16 bytes, convert pairs with
  `(short_le / 32768.0f)` — do not divide by 32767.
- Do not apply AGC/normalization that changes absolute scale relative to
  PCM16/32768; the training features assume that scale.  Clipping to
  `[-1, 1]` is fine/expected.
- Run inference on a background thread/executor (not the Android UI thread);
  the graph embeds the log-mel frontend and normally takes only a few ms on
  modern phone CPUs.
- Model input is fixed batch 1 and fixed length 48,000; do not feed variable
  length buffers directly.

## Reproduce / re-export

```bash
# smoke test (CPU, < 1 min)
.venv/bin/python train_custom.py --smoke-test

# full LOSO (11 folds, 80 epochs each)
.venv/bin/python train_custom.py --epochs 80 --batch-size 32 --num-workers 0 --lr 0.02 --bf16

# final all-speaker model for deployment
.venv/bin/python train_custom.py --train-all --epochs 80 --batch-size 32 --num-workers 0 --lr 0.02 --bf16

# export ONNX + TFLite + manifest + copy metrics/confusion matrix
.venv/bin/python export_models.py --checkpoint checkpoints/final_all.pt --results-dir results
```

Export dependencies installed in `.venv`: `onnx`, `onnxruntime`,
`onnx2tf`, `tensorflow`, `ai-edge-litert`, `scikit-learn`, `matplotlib`.
ONNX is exported with PyTorch's legacy TorchScript exporter at opset 17 and
checked with `onnxruntime`; TFLite is generated with
`onnx2tf -kat audio` (flatbuffer float32) and checked with the LiteRT/TFLite
interpreter.  `torchaudio.load()` is intentionally never used (FFmpeg/TorchCodec
are unavailable); all WAV decoding uses `soundfile`.
