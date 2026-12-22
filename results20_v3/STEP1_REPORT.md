# Step 1 report: single-model v3 experiments (German 20-class KWS)

Scope: **step 1 only** - improve single-model training on the existing dataset,
select the best single model, run the full speaker-disjoint LOSO evaluation,
package it, and document whether v3 beats v2 and whether step-4
ensembling/distillation is worthwhile. No multi-seed ensemble, teacher model,
or distillation was built in this step. Preserved artifacts (`results/`,
`checkpoints/`, `exports/`, `results20/`, `checkpoints20/`, `exports20/`,
`results20_v2/`, `checkpoints20_v2/`, `exports20_v2/`) were not modified.

## Implemented step-1 options (all default-off / v2-neutral)

- Class weighting (`--class-weighting none|inverse|effective`), class-balanced
  sampling (`--class-balanced-sampling`), focal loss (`--focal-gamma`).
- EMA (`--ema-decay`, `--ema-start-epoch`), top-k checkpoint soup
  (`--topk-avg`), model-selection state (`--model-select raw|best`), augmentation
  curriculum (`--aug-curriculum-epochs`, `--aug-curriculum-start`), clean-sample
  probability retention (`--clean-prob`).
- Temperature calibration fitted **only** on the speaker-disjoint inner
  validation commands plus fixed validation noise pool
  (`--calibrate-temperature`), with raw metrics unchanged and calibrated
  threshold analysis stored separately.
- Waveform preload I/O optimization (`--preload-waveforms`), parallel fold
  execution (`--fold-parallel`), 20-class checkpoint continuation
  (`--warm-start` accepts 19-class expansion or 20-class continuation; initial
  state retained as epoch-0 inner-validation candidate), per-fold continuation
  directory (`--warm-start-dir`), and v3-aware threshold lookup in
  `predict_wav.py`.

## Experimental progression

### 1. Fast parallel screening (exploratory only)

Fast screens used `--threads 1 --num-workers 0` with OpenMP thread env pinned
to 1 so multiple jobs could run concurrently. This changes numeric trajectory
and dropout RNG relative to the exact v2 environment: the same-environment
control `c12zc` scored only **44.27%** raw command accuracy versus stored v2
**67.18%**. Therefore fast-screen values are **not directly comparable to
stored v2** and were used only for hypothesis generation.

| Fast-screen experiment (`c12zc` unless noted) | Raw command acc | Raw macro F1 | Raw neg rejection | Notes |
|---|---:|---:|---:|---|
| baseline control (`threads=1/workers=0`, `c12zc`) | 44.27% | 0.3984 | 98.98% | same-env control |
| clean_prob 0.25 + curriculum 30/0.3 | 44.27% | 0.3712 | 98.98% | no gain |
| class weighting `inverse` | 51.91% | 0.5142 | 99.39% | single-fold only |
| class-balanced sampling | 54.96% | 0.5461 | 98.78% | single-fold only |
| focal gamma 1.0 | 71.76% | 0.6981 | 98.17% | initially promising, later failed exact env |
| 19-class checkpoint warm-start (`checkpoints/fold_c12zc.pt`) | 77.10% | 0.7608 | 99.59% | legacy 19-class checkpoint |
| warm-start `o08ea` | 42.42% | 0.3984 | 99.39% | legacy 19-class checkpoint |
| warm-start `v01na` | 39.39% | 0.3272 | 97.35% | legacy `v01na` checkpoint weak; non-robust |
| warm-start + focal gamma 1.0, 3-fold mean | 55.19% | 0.5479 | 99.19% | `c12zc` .7099 / `o08ea` .4394 / `v01na` .5076 |
| EMA decay 0.995 + top-3 soup + model-select best, 3-fold mean | 42.28% | 0.3893 | 98.98% | `c12zc` .4733 / `o08ea` .4091 / `v01na` .3864 |
| EMA/soup fixed-RNG retest (`c12zc`) | 55.73% | 0.4929 | 99.19% | RNG fork fix; not consistently better |

The auxiliary EMA/soup model construction was fixed to use
`torch.random.fork_rng(devices=[])` so it no longer consumes global Torch RNG;
the baseline control remained unchanged. Legacy 19-class warm-start was dropped
because its gains were non-robust and `v01na`'s preserved checkpoint was weak.
Class weighting/sampling/EMA/soup/clean/curriculum were not selected for the
finalist because they showed no consistent multi-fold benefit under a directly
comparable environment.

### 2. Exact-environment focal screening

An exact-v2-environment sweep (`--threads 4 --num-workers 4`, OMP env cleared,
2 concurrent jobs) tested focal gamma 1.0 on `c12zc/o08ea/v01na`, plus planned
gamma 0.5, gamma 2.0, and focal+sampler variants. It was stopped once
`c12zc`/`o08ea` were clearly not a robust win:

| Exact-env experiment | Fold | Raw command acc | Raw macro F1 | Raw neg rejection | Status |
|---|---|---:|---:|---:|---|
| v2 stored baseline | `c12zc` | 67.18% | 0.6266 | 99.59% | reference |
| v2 stored baseline | `o08ea` | 28.03% | 0.2406 | 98.57% | reference |
| v2 stored baseline | `v01na` | 66.67% | 0.6683 | 98.98% | reference |
| focal gamma 1.0 | `c12zc` | 51.15% | 0.4467 | 97.96% | completed |
| focal gamma 1.0 | `o08ea` | 38.64% | 0.3339 | 98.98% | completed |
| focal gamma 1.0 | `v01na` | - | - | - | aborted ~epoch 23/80 |
| focal gamma 0.5 / 2.0 / focal+sampler | - | - | - | - | aborted before completion; no summary |

Because `c12zc` fell 16.0 pp below v2 while `o08ea` rose 10.6 pp, focal loss
could not robustly beat v2 on the 3-fold screen and was not selected. Partial
exact artifacts are preserved with a status note under
`results20_v3/experiments/screen_focal1_exact_e80/`.

### 3. 20-class continuation of v2 fold models (selected recipe)

Because the existing v2 fold models already respected the speaker-disjoint
validation protocol and excluded each held-out speaker, continuing each model
for a short second cosine cycle is a legitimate single-model refinement. The
20-class continuation warm-starts from the exact v2 fold checkpoint (initial
state scored as epoch-0 candidate so a worse continuation is discarded), uses
40 epochs, base lr 0.02 scaled by 0.25 to 0.005, warmup 2, cosine LR, same
v2 defaults/augmentation/negative split/seed 42, exact `--threads 4
--num-workers 4` environment.

3-fold exact-env screen (`screen_continue40_v2_e80`):

| Fold | v2 raw acc | continuation raw acc | delta | v2 macro F1 | continuation macro F1 | continuation raw neg rej | selected epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c12zc` | 67.18% | 65.65% | -1.53 pp | 0.6266 | 0.6072 | 98.98% | 7 |
| `o08ea` | 28.03% | 30.30% | +2.27 pp | 0.2406 | 0.2571 | 98.37% | 22 |
| `v01na` | 66.67% | 77.27% | +10.61 pp | 0.6683 | 0.7690 | 97.76% | 14 |
| **3-fold aggregate** | **53.92%** | **57.72%** | **+3.76 pp** | per-fold mean 0.5118 | per-fold mean 0.5444 | 98.98% | - |

The continuation improved the 3-fold aggregate by +3.76 pp raw command
accuracy and was selected for the full 11-fold run and final deployment model.

### 4. Full 11-fold exact-env v3 LOSO result

Command used exact v2 environment (`--threads 4 --num-workers 4`, OMP env
cleared, 2 concurrent fold jobs, seed 42, bf16, speaker-disjoint inner
validation, negative fraction 0.05, same negative split/salt), warm-starting
each fold from `checkpoints20_v2/fold_<speaker>.pt`, with inner-validation-only
temperature calibration enabled (raw metrics unaffected). The full run
finished in 52.8 min with 0 failed jobs.

| Metric | v2 | v3 | v3-v2 |
|---|---:|---:|---:|
| 20-class overall accuracy | 62.44% | **64.40%** | +1.96 pp |
| 20-class macro F1 | 0.5125 | **0.5346** | +0.0221 |
| 19-command raw accuracy | 50.07% | **52.69%** | +2.62 pp |
| 19-command raw macro F1 | 0.4891 | **0.5122** | +0.0231 |
| command class-19 rejections | 22/1450 | 17/1450 | -5 |
| raw negative rejection / FAR | 98.98% / 1.02% | 98.98% / 1.02% | unchanged |
| raw real_bg / synthetic rejection | 98.15% / 100.00% | 98.15% / 100.00% | unchanged |
| recommended threshold | 0.49 | 0.48 | -0.01 |
| thresholded command coverage | 40.55% | 50.07% | +9.52 pp |
| accuracy on accepted commands | 75.68% | 75.21% | -0.47 pp |
| thresholded command accuracy | 30.69% | **37.66%** | +6.97 pp |
| thresholded command macro F1 | 0.4010 | **0.4702** | +0.0692 |
| thresholded negative rejection | 100.00% | 100.00% | unchanged |
| `11_Stop movement` raw recall / F1 | 22.73% / 0.3030 | 22.73% / 0.2778 | recall unchanged, F1 -0.0252 |
| `11_Stop movement` thresholded recall | 9.09% | 13.64% | +4.55 pp |

Per-speaker changes were not uniform: 8 of 11 speakers improved or tied raw
command accuracy (`v01na` +10.61 pp, `r09aa` +8.33 pp, `r10uo` +6.82 pp,
`e06ar` +4.55 pp, `l11it` +3.05 pp, `o08ea` +2.27 pp, `u07ua` +1.52 pp,
`i08uu` 0.00 pp because it retained the original v2 state), while `l04ac`
(-4.55 pp), `a10og` (-2.27 pp), and `c12zc` (-1.53 pp) declined. Per-speaker
v3 raw accuracy still spans 30.30%-77.27%. Temperature calibration improved
inner-validation NLL (fold temperatures 0.67-0.87; final-model T=0.847), but
the calibrated threshold 0.59 gave slightly lower thresholded command accuracy
37.17% / F1 0.4683 than the uncalibrated threshold 0.48; raw logits and
threshold 0.48 are therefore used for export.

## Final model and package

- Final all-speaker checkpoint: `checkpoints20_v3/final_all.pt`, warm-started
  from `checkpoints20_v2/final_all.pt`, 40 continuation epochs, best epoch 30,
  validation speaker `i08uu` (132 commands; excluded from training), training
  split 1,318 commands and 69 negatives per epoch, inner-val command accuracy
  56.82%, selection score 0.6892.
- Export: `exports20_v3/bcresnet20_v3.onnx`, `bcresnet20_v3.tflite`,
  `labels.json`, `export_manifest.json`, `metrics.json`, confusion matrices,
  `onnx2tf.log`, `EXPORT.md`. Input `audio` float32 `[1,1,48000]`, output
  `logits` float32 `[1,20]` raw logits; fixed-op log-mel frontend matches
  `utils.LogMel` (max abs error 2.77e-5); ONNX/TFLite parity max abs logit
  error <= 6.44e-6 with 100% top-1 agreement on 64 held-out samples; label 19
  is `20_No_Command`.
- `predict_wav.py` verified with v3 files: default threshold 0.48, class-19
  rejection (`rejected_no_command`) on a real background window, and
  `uncertain_below_threshold` when using `--threshold 0.999`.

## Which changes helped / did not help

**Helped (selected):** second cosine-cycle continuation of the 20-class v2
checkpoints with epoch-0 initial-state retention under the same speaker-disjoint
protocol; exact-v2 execution environment (`threads=4`, `num_workers=4`) for
comparable/deterministic training; inner-validation temperature calibration as
diagnostic (calibration itself did not improve decision thresholds, so it is
reported separately rather than applied to exported logits).

**Not selected:** focal loss (failed corrected exact-env check), inverse class
weighting / class-balanced sampling (no robust multi-fold gain; `effective`
weighting implemented but not screened), EMA/top-k soup (no consistent gain
after RNG fix), clean-prob/curriculum (no gain), legacy 19-class warm-start
(non-robust and weak on `v01na`). Waveform preloading and parallel fold
execution are I/O/wall-clock conveniences, not accuracy changes; final checkpoints
were trained with exact v2 worker settings.

## Deployment recommendation and step-4 assessment

- **Deploy v3 if a single model is required.** It beats v2 on all primary
  aggregate metrics (raw command accuracy +2.62 pp, macro F1 +0.0231, 20-class
  accuracy +1.96 pp, thresholded command accuracy +6.97 pp, thresholded macro
  F1 +0.0692) with identical raw negative rejection/FAR and 100% thresholded
  negative rejection, same input/output contract, and verified ONNX/TFLite
  parity. Use `exports20_v3/bcresnet20_v3.tflite` (primary) or `.onnx`,
  threshold 0.48, hard class-19 rejection, and the existing Flutter integration
  policy described in `exports20_v3/EXPORT.md`.
- **Caveats before real-device deployment:** v3 is a continuation, not a
  from-scratch retrain; improvements are uneven across speakers; the rare
  `11_Stop movement` class still has only 22 clips and raw F1 slightly dropped;
  the final model holds out speaker `i08uu` from training; there is no OOV
  speech corpus and only one real background recording; multi-seed variance
  was not measured.
- **Is step 4 (ensemble/distillation) worthwhile?** Yes as a bounded follow-up
  if accuracy/robustness targets justify additional training budget, but not as
  a prerequisite for deploying v3. The large per-speaker spread and remaining
  raw/thresholded gap suggest variance-reduction/macro-F1 gains are plausible
  from dedicated multi-model averaging and distillation into one student, and
  step 4 can reuse the preserved speaker-disjoint LOSO + fixed held-out
  negative protocol. However, no ensemble/distillation gain has been measured
  yet, and the dataset limitations (11 speakers, rare class, one noise
  recording, no OOV speech) mean step 4 is unlikely to solve OOV rejection or
  rare-class coverage on its own. A sensible step-4 plan: (1) run a small
  multi-seed single-model replicate baseline for variance estimation; (2) train
  genuinely distinct single models/teachers on the same folds; (3) evaluate
  dedicated ensembles and distill into the single BC-ResNet-20 student; (4)
  keep v3 as the deployment fallback unless step 4 beats v3 by a margin larger
  than seed noise on raw command accuracy/macro F1 while preserving negative
  FAR and threshold policy. Do not average the existing 11 LOSO fold checkpoints
  as a shortcut: each fold model excludes a different speaker and they were not
  trained as independent members of one ensemble.
