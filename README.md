# Broadcasted Residual Learning for Efficient Keyword Spotting.
This repository contains the implementation for the paper presented in

**Byeonggeun Kim<sup>\*1</sup>, Simyung Chang<sup>\*1</sup>, Jinkyu Lee<sup>1</sup>, Dooyong Sung<sup>1</sup>, "Broadcasted Residual Learning for Efficient Keyword Spotting", Interspeech 2021.** [[ArXiv]](https://arxiv.org/abs/2106.04140)

*Equal contribution
<sup>1</sup> Qualcomm AI Research (Qualcomm AI Research is an initiative of Qualcomm Technologies, Inc.)

It contains the keyword spotting standard benchmark, [Google speech command datasets v1 and v2](https://arxiv.org/abs/1804.03209).

## Abstract
![! an image](resources/method.png)

We propose a broadcasted residual learning method for keyword spotting that achieves high accuracy with small model size and computational load, making it well-suited for use on resource-constrained devices such as mobile phones. The method involves configuring most of the residual functions as 1D temporal convolutions while still allowing 2D convolutions via a broadcasted-residual connection that expands the temporal output to the frequency-temporal dimension. This approach enables the network to effectively represent useful audio features with much less computation than conventional convolutional neural networks. We also introduce a novel network architecture called the Broadcasting-residual network (BC-ResNet) that leverages this broadcasted residual learning approach, and we describe how to scale the model according to the target device's resources. BC-ResNets achieve state-of-the-art results, achieving 98.0% and 98.7% top-1 accuracy on Google speech command datasets v1 and v2, respectively. Our approach consistently outperforms previous approaches while using fewer computations and parameters.

## Getting Started

### Prerequisites
This code requires the following:
* python >= 3.6
* pytorch >= 1.7.1

### Installation
```
conda create -n bcresnet python=3.6
conda activate bcresnet
conda install pytorch==1.7.1 torchvision==0.8.2 torchaudio==0.7.2 -c pytorch
conda install tqdm, requests
```


## Usage
Here are some examples of how to use the code:

1. To use BCResNet-8 with GPU 0 and GSC dataset v2, and download the dataset, run the following command:
```
python main.py --tau 8 --gpu 0 --ver 2 --download
```
2. To use BCResNet-1 with GPU 1 and GSC dataset v1, and skip downloading the dataset, run the following command:
```
python main.py --tau 1 --gpu 1 --ver 1
```
The downloaded dataset will be saved to the data/ directory by default.

## German 20-class NeuroClutch pipeline (19 commands + `20_No_Command`)

This repository contains a complete training, LOSO evaluation, inference and
Android export pipeline for the German keyword-spotting dataset under
`data/Snippets_3s_16k` (3 s, mono, 16 kHz, PCM16 WAVs).

The current **20-class v4** model keeps the existing 19 command labels at
indices `0..18` in sorted folder order and adds index `19` named
**`20_No_Command`** (silence / background noise / no-command). It uses the
**speaker-disjoint validation** protocol (`--val-mode speaker`). v4 is a single
complete 20-class model trained as a 20-epoch continuation of the v3 all-speaker
checkpoint with targeted weak-class oversampling (`11_Stop movement=4`,
`01_Trigger photo=2`, `08_Zoom out=2`) and mild realistic augmentation applied
globally to all command classes (initial v3 state retained as an epoch-0
inner-validation candidate); it is not an ensemble or distillation. Class 19
is trained from real background-noise windows cut from
`data/NeuroOP_Geräusche_echt_241111.m4a` (deterministic 70/10/20
train/val/held-out split) plus deterministic low-level synthetic white/pink
noise. No TTS/external speech was used. There is **no separate out-of-vocabulary
(OOV) speech corpus**: the model was **not** trained on OOV speech; unknown
speech rejection relies on the confidence threshold.

Current v4 outputs live in **`results20_v4/`, `checkpoints20_v4/`, and
`exports20_v4/`** (`bcresnet20_v4.onnx` / `bcresnet20_v4.tflite`). Earlier
artifacts are preserved untouched for comparison: the **v3 20-class** model in
`results20_v3/`, `checkpoints20_v3/`, `exports20_v3/` (raw command accuracy
52.69 %, macro F1 0.5122, threshold 0.48), the **v2 20-class** model in
`results20_v2/`, `checkpoints20_v2/`, `exports20_v2/` (raw command accuracy
50.07 %, macro F1 0.4891), the **19-class baseline** in `results/`,
`checkpoints/`, `exports/` (LOSO accuracy 48.28 %, macro F1 0.4806, recommended
threshold 0.59, 1,450 evaluated command samples), and the **legacy 20-class v1**
model in `results20/`, `checkpoints20/`, `exports20/` (trained with the old
sample-hash validation split). The NeuroClutch Flutter app has been updated to
bundle the v4 TFLite asset and threshold `0.46`.

```bash
# One-time noise preprocessing: GStreamer M4A -> cached 16 kHz mono PCM16 WAV,
# cut into 1,345 non-overlapping 3.0 s windows (training uses soundfile only)
.venv/bin/python negative_data.py --prepare

# Fast CPU smoke test using real and synthetic negatives
.venv/bin/python train_custom.py --smoke-test

# Full 11-fold v4 leave-one-speaker-out evaluation: 20-epoch continuation from
# the preserved v3 per-fold checkpoints via --warm-start-dir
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
  --results-dir results20_v4 --checkpoint-dir checkpoints20_v4

# Final v4 all-speaker deployment model (same speaker-disjoint split as v2/v3)
.venv/bin/python train_custom.py --train-all --epochs 20 --batch-size 32 \
  --num-workers 4 --threads 4 --lr 0.02 --bf16 --val-mode speaker --val-fraction 0.10 \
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
.venv/bin/python export_models.py --checkpoint checkpoints20_v4/final_all.pt \
  --results-dir results20_v4 --output-dir exports20_v4 \
  --onnx-name bcresnet20_v4.onnx --tflite-name bcresnet20_v4.tflite
```

The preserved v3 and v2 full-LOSO/final/export commands are documented in
`exports20_v3/EXPORT.md` and `exports20_v2/EXPORT.md`; v2/v3 behavior remains
the default when no new flags are passed.

Useful options: `--speaker o08ea` / `--folds o08ea,c12zc` to run selected LOSO
folds, `--train-all`, `--smoke-test`, `--negative-fraction` (default 0.05;
3 %, 5 %, 10 % supported), `--negative-real-fraction`, `--noise-split-salt`,
`--real-noise-gain-min-db`/`--max-db`, `--synthetic-types`,
`--synthetic-rms-levels-db`, `--bg-aug-prob`, `--bg-aug-snr-min-db`/`--max-db`,
`--warm-start` (19-class checkpoint expansion or 20-class continuation),
`--warm-start-dir` (per-fold `fold_<speaker>.pt` continuation for LOSO),
`--warm-start-lr-scale`, `--tau {1,1.5,2,3,6,8}`, `--epochs`, `--batch-size`,
`--num-workers`, `--device`, `--threads`, `--bf16`, `--noise-dir`,
`--results-dir`, `--checkpoint-dir`, and `--threshold` in `predict_wav.py`.
Step-1 single-model options (all default-off / v2-neutral): `--class-weighting
{none,inverse,effective}`, `--effective-number-beta`, `--class-balanced-sampling`,
`--class-oversample LABEL_OR_INDEX=FACTOR` (repeatable; v4 targeted oversampling),
`--focal-gamma`, `--ema-decay`, `--ema-start-epoch`, `--topk-avg`,
`--model-select {raw,best}`, `--clean-prob`, `--aug-curriculum-epochs`,
`--aug-curriculum-start`, `--calibrate-temperature`, `--preload-waveforms`, and
`--fold-parallel` (with `--fold-worker-threads`/`--fold-worker-num-workers`).

### Speaker-grouped validation and extended augmentation (ablation-ready)

The default inner-validation split is now **speaker-disjoint** (`--val-mode
speaker`, the default): validation speakers are selected deterministically by
SHA-256 ranking (`--val-split-salt`) and all their clips are held out from
checkpoint selection, so validation is no longer measured on speakers seen in
training.  `--val-fraction` is the fraction of training-pool speakers (rounded,
minimum 1, maximum `n_speakers - 1`); use `--val-speakers a10og,c12zc` to pin
explicit validation speakers.  The legacy same-speaker sample hash split is
still available with `--val-mode sample` (and reproduces the protocol used for
the preserved `results20/` v1 artifacts).  Per-fold `val_speakers` and
`val_mode` are recorded in `results20_v2/metrics.json` and fold checkpoints.

Extended augmentations live in `augmentations.py` and are wired through
`AugmentConfig` / `train_custom.py`.  All new switches are disabled by default
(so legacy augmentation behaviour is preserved); enable them explicitly.  All
draws are deterministic per `(seed, epoch, sample)`:

- **Independent pitch shift** (duration-preserving phase vocoder):
  `--pitch-prob`, `--pitch-semitones-min`, `--pitch-semitones-max`
  (e.g. `-2 2`).  The existing `--speed-min`/`--speed-max` linear-resampling
  perturbation still changes tempo and pitch together.
- **VTLP-style frequency warping** on log-mel: `--vtlp-prob`,
  `--vtlp-alpha-min`, `--vtlp-alpha-max` (e.g. `0.9 1.1`).
- **RIR convolution** (real bank or synthetic exponentially-decaying RIR):
  `--rir-prob`, `--rir-dir <processed_rirs/>` (optional; if omitted or not
  chosen per draw, synthetic RIRs are generated), `--rir-real-prob`,
  `--rir-rt60-min`/`--max`, `--rir-wet-min`/`--max`.
- **Random channel EQ** (spectral tilt + high-pass + low-pass):
  `--eq-prob`, `--eq-tilt-min`/`--max` (dB/octave), `--eq-highpass-min-hz`/
  `--max-hz`, `--eq-lowpass-min-hz`/`--max-hz`.
- **Feature mixup** with soft targets: `--mixup-alpha` (0 disables; e.g.
  `0.4`) and `--mixup-prob` (default 1.0).  Uses soft-target cross-entropy and
  honors `--label-smoothing`.
- **Stronger SpecAugment**: existing `--specaug-prob`, `--freq-mask-num`,
  `--freq-mask-param`, `--time-mask-num`, `--time-mask-param`,
  `--specaug-fill`; use e.g. `--specaug-prob 0.8 --freq-mask-num 2
  --freq-mask-param 8 --time-mask-num 2 --time-mask-param 20`.

Example one-fold strong-augmentation pilot:

```bash
.venv/bin/python train_custom.py --speaker o08ea --epochs 80 --batch-size 32 \
  --num-workers 4 --threads 4 --lr 0.02 --bf16 \
  --val-mode speaker --val-fraction 0.1 \
  --pitch-semitones-min -2 --pitch-semitones-max 2 \
  --speed-min 0.85 --speed-max 1.15 --time-shift 0.3 \
  --vtlp-prob 0.5 --vtlp-alpha-min 0.9 --vtlp-alpha-max 1.1 \
  --rir-prob 0.4 --rir-rt60-min 0.15 --rir-rt60-max 0.8 \
  --rir-wet-min 0.15 --rir-wet-max 0.5 \
  --eq-prob 0.5 --eq-tilt-min -2 --eq-tilt-max 2 \
  --bg-aug-prob 0.5 --bg-aug-snr-min-db -5 --bg-aug-snr-max-db 20 \
  --specaug-prob 0.8 --freq-mask-num 2 --freq-mask-param 8 \
  --time-mask-num 2 --time-mask-param 20 \
  --mixup-alpha 0.4 --mixup-prob 0.5 \
  --results-dir results20_v2/abl_strong_aug/o08ea \
  --checkpoint-dir results20_v2/abl_strong_aug/checkpoints_o08ea
```

Note: `--rir-dir` expects WAV/FLAC/OGG RIRs (resampled to 16 kHz, truncated to
2 s, unit-L2 normalized); without it, synthetic RIRs are generated on the fly.
Baseline/ablation comparisons should keep the same held-out speaker folds and
use `--val-mode speaker` for new model selection; the checked-in
`results20_v2/` and `results20_v3/` numbers both use speaker-disjoint
validation and the default augmentation recipe. Exploratory
strong/moderate extended-augmentation diagnostics on fold `c12zc`
underfit/underperformed and are preserved in `results20_v2/diagnostics/`; they
were not selected for the v2 or v3 full run. The v4 step applies only a mild
global extended-augmentation recipe together with weak-class oversampling
(`results20_v4/STEP2_REPORT.md`); with no new flags the v2/v3 default recipe is
unchanged.

`predict_wav.py` auto-detects 19-class vs 20-class models.  For a 20-class
model it computes softmax over all 20 logits; argmax `19` (`20_No_Command`) is
always rejected as silence/background/no-command, otherwise the top-1 command
is accepted only if its probability is >= the tuned threshold (else rejected as
uncertain / ask to repeat).  It supports `--json` and configurable thresholds.

Outputs (current v4):

- `results20_v4/`: `metrics.json` (20-class, 19-command-only, negative
  rejection/FAR raw + thresholded, per-source/kind negative breakdown,
  per-speaker and per-command metrics, threshold sweep, temperature calibration
  diagnostics, baseline comparison, rare-class warnings), `labels.json`
  (`"0"`..`"19"`), `confusion_matrix.csv/png`,
  `confusion_matrix_commands.csv/png`, `out_of_fold_predictions.csv`
  (`prob_0`..`prob_19`), per-fold histories in `folds/`, dataset validation,
  negative pool/split metadata (`negative_pool.json`, `negative_split.csv`),
  `final_train_summary.json`, `final_experiment_spec.json`, `commands.txt`,
  `STEP2_REPORT.md` (targeted augmentation experiment log and v4 decision), and
  completed screening/full runs under `experiments/`.
- `checkpoints20_v4/`: final all-speaker continuation model (`final_all.pt`)
  with `num_classes=20`, 20 labels including `20_No_Command`, and
  `val_mode=speaker` validation metadata.
- `exports20_v4/`: `bcresnet20_v4.onnx`, `bcresnet20_v4.tflite`, `labels.json`,
  `export_manifest.json`, `metrics.json`, confusion matrix artifacts,
  `onnx2tf.log`, `EXPORT.md`.
- Preserved earlier artifacts: v3 20-class stays in `results20_v3/`,
  `checkpoints20_v3/`, `exports20_v3/`; v2 20-class stays in `results20_v2/`,
  `checkpoints20_v2/`, `exports20_v2/`; the 19-class baseline stays in
  `results/`, `checkpoints/`, `exports/`, and root `EXPORT.md`; the legacy
  20-class v1 model stays in `results20/`, `checkpoints20/`, `exports20/`, and
  `exports20/EXPORT.md`.

`train_custom.py` validates the command loader (sorted class folder ordering,
1,450 WAVs, 48,000 samples each, 11 speakers, manifest consistency) before
training and uses `soundfile` for WAV decoding (never `torchaudio.load()`).
Reported metrics are always on speaker-disjoint LOSO folds; in v2, v3 and v4 the
inner validation is also speaker-disjoint (one training-pool speaker
deterministically held out from checkpoint selection, plus the fixed validation
noise pool).
Balanced checkpoint selection combines command accuracy, command macro F1 and
negative rejection.  Hard data limitations: no OOV speech corpus, only one real
background-noise recording, synthetic white/pink noise is not a substitute for
real device/OR data, and only 11 speakers with limited phrase variants.

### 20-class v4 results summary (full LOSO, speaker-disjoint validation, 5% negatives, 20-epoch targeted-augmentation continuation from v3)

- 20-class overall LOSO accuracy **65.89%**, macro F1 **0.5643** (includes
  class 19; 1,450 commands + 491 fixed held-out negatives).
- 19-command-only raw accuracy **54.76%**, macro F1 **0.5429** (v3: 52.69% /
  0.5122; delta +2.07 pp / +0.0307). Only 2/1450 commands (0.14%) were argmax
  class 19 (v3: 17). A 20-epoch no-augmentation continuation control reached
  55.10% / 0.5396, so most aggregate gain over v3 is extra training; the
  targeted recipe adds +0.0033 macro F1 over control and the larger weak-class
  gains.
- Held-out negative rejection raw argmax **98.78%**, FAR **1.22%** (6/491
  accepted; real_bg 97.78% / FAR 2.22%, synthetic white/pink 100%), one more
  false accept than v3/control. At the recommended threshold, negative
  rejection is 100% / FAR 0%.
- Recommended OOF threshold **0.46**: command coverage 53.4%, accepted-command
  accuracy 75.32%, thresholded command accuracy **40.21%**, thresholded command
  macro F1 **0.5111**; command rejections 676/1450 (2 class-19 argmax + 674
  below threshold).
- Weak-class gains: `11_Stop movement` raw recall/F1 22.73%/0.2778 ->
  **59.09%/0.4561**, thresholded recall 13.64% -> **40.91%**;
  `01_Trigger photo` raw recall 28.79% -> **46.97%** (F1 0.3040 -> 0.3669,
  thresholded recall 9.09% -> 18.18%); `08_Zoom out` raw recall 29.09% ->
  **40.00%** (F1 0.3951 -> 0.4783, thresholded recall 18.18% -> 27.27%).
- Per-speaker raw accuracy improved or tied on 10/11 speakers versus v3
  (largest gains `a10og` +10.61 pp, `e06ar` +9.09 pp, `v01na` +5.30 pp;
  `c12zc`, `l04ac`, `l11it` retained the v3 epoch-0 state, `o08ea`/`r10uo`
  tied raw accuracy); `r09aa` declined -6.06 pp. Per-speaker raw accuracy
  range 30.3%-82.6%.
- Final deployment model: warm-started from `checkpoints20_v3/final_all.pt`,
  20 epochs, best epoch 6, validation speaker `i08uu` (132 commands, excluded
  from training), training split 1,318 original commands from the other 10
  speakers (1,488 command slots after oversampling) + 78 negatives. ONNX/TFLite
  parity max abs logit error <= 5.72e-6 on 64 held-out samples (48 commands
  from final-validation speaker `i08uu` + 16 held-out negatives).
- Experiment details, 3-fold screens, continuation control, and caveats: see
  `results20_v4/STEP2_REPORT.md` and `exports20_v4/EXPORT.md`. No TTS samples
  were used; multi-seed variance replicates were not run.

### 20-class v3 results summary (full LOSO, speaker-disjoint validation, 5% negatives, 40-epoch continuation from v2)

- 20-class overall LOSO accuracy **64.40%**, macro F1 **0.5346** (includes
  class 19; 1,450 commands + 491 fixed held-out negatives).
- 19-command-only raw accuracy **52.69%**, macro F1 **0.5122** (v2: 50.07% /
  0.4891; delta +2.62 pp / +0.0231). Only 17/1450 commands (1.17%) were argmax
  class 19 (v2: 22).
- Held-out negative rejection raw argmax **98.98%**, FAR **1.02%** (5/491
  accepted; real_bg 98.15% / FAR 1.85%, synthetic white/pink 100%), identical
  to v2. At the recommended threshold, negative rejection is 100% / FAR 0%.
- Recommended OOF threshold **0.48**: command coverage 50.1%
  (v2 40.6%), accepted-command accuracy 75.21% (v2 75.68%), thresholded command
  accuracy **37.66%** (v2 30.69%), thresholded command macro F1 **0.4702**
  (v2 0.4010); command rejections 724/1450 (17 class-19 argmax + 707 below
  threshold).
- Per-speaker raw accuracy improved or tied on 8/11 speakers (largest gains
  `v01na` +10.61 pp, `r09aa` +8.33 pp, `r10uo` +6.82 pp; declines `l04ac`
  -4.55 pp, `a10og` -2.27 pp, `c12zc` -1.53 pp); `i08uu` retained its v2
  state via the epoch-0 retention rule. Per-speaker raw accuracy range
  30.3%-77.3%. Rare class `11_Stop movement` (support 22) raw recall 22.73%,
  raw F1 0.2778 (v2 0.3030), thresholded recall 13.64% (v2 9.09%).
- Inner-validation-only temperature calibration improved validation NLL but
  the calibrated threshold 0.59 gave slightly lower thresholded accuracy/F1
  than uncalibrated threshold 0.48; exported artifacts use raw logits with
  threshold 0.48.
- Final deployment model: warm-started from `checkpoints20_v2/final_all.pt`,
  40 epochs, best epoch 30, validation speaker `i08uu` (132 commands, excluded
  from training), training split 1,318 commands from the other 10 speakers.
  ONNX/TFLite parity max abs logit error <= 6.44e-6 on 64 held-out samples
  (48 commands from final-validation speaker `i08uu` + 16 held-out negatives).
- Step-1 experiment details (screening of focal loss, class weighting,
  sampling, EMA/soup, clean/curriculum, continuation) and step-4
  ensemble/distillation recommendation: see `results20_v3/STEP1_REPORT.md` and
  `exports20_v3/EXPORT.md`. No multi-seed variance replicates were run in this
  step; step-4 is recommended as a bounded follow-up but is not a prerequisite
  for deploying v3.

### 20-class v2 results summary (80-epoch full LOSO, speaker-disjoint validation, 5% negatives, warm-start not used)

- 20-class overall LOSO accuracy **62.44%**, macro F1 **0.5125** (includes
  class 19; 1,450 commands + 491 fixed held-out negatives).
- 19-command-only raw accuracy **50.07%**, macro F1 **0.4891** (19-class
  baseline: 48.28% / 0.4806; delta +1.79 pp / +0.0084). Only 22/1450 commands
  (1.52%) were argmax class 19.
- Held-out negative rejection raw argmax **98.98%**, FAR **1.02%** (5/491
  accepted; real_bg 98.15% / FAR 1.85%, synthetic white/pink 100%). At the
  recommended threshold, negative rejection is 100% / FAR 0%.
- Recommended OOF threshold **0.49**: command coverage 40.6%, accepted-command
  accuracy 75.68%, thresholded command accuracy 30.69%, command rejections
  862/1450 (59.4%: 22 class-19 argmax + 840 below threshold).
- One-fold 20-epoch pilot selected `--negative-fraction 0.05` over 0.10; pilot
  and full metrics are in `results20_v2/pilot_comparison.json` and
  `results20_v2/metrics.json`. Strong/moderate extended-augmentation
  diagnostics underfit on this fold and are preserved in
  `results20_v2/diagnostics/`.
- Background command-phrase screen flagged 0/1345 real windows (conservative
  11-model 19-class ensemble; no transcription/OOV corpus).
- Deployment/parity contract and limitations: see `exports20_v2/EXPORT.md`.
  ONNX/TFLite parity max abs logit error <= 6.2e-6 on 64 held-out samples
  (48 command WAVs from the speaker-disjoint final-validation speaker + 16
  held-out negatives).

### Legacy 20-class v1 results summary (preserved, sample-hash validation split)

- 20-class overall LOSO accuracy **67.90%**, macro F1 **0.5861**; 19-command-only
  raw accuracy **57.17%**, macro F1 **0.5650**; held-out negative rejection raw
  argmax **99.59%**, FAR **0.41%**; recommended threshold **0.47**.
- Artifacts remain in `results20/`, `checkpoints20/`, `exports20/`, with
  deployment contract in `exports20/EXPORT.md`.

## Reference
If you find our work useful for your research, please cite the following:
```
@inproceedings{kim21l_interspeech,
  author={Byeonggeun Kim and Simyung Chang and Jinkyu Lee and Dooyong Sung},
  title={{Broadcasted Residual Learning for Efficient Keyword Spotting}},
  year=2021,
  booktitle={Proc. Interspeech 2021},
  pages={4538--4542},
  doi={10.21437/Interspeech.2021-383}
}
```