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

## German 19-command NeuroClutch pipeline

This repository also contains a complete training, LOSO evaluation, inference
and Android export pipeline for the German 19-command keyword-spotting dataset
under `data/Snippets_3s_16k` (3 s, mono, 16 kHz, PCM16 WAVs).

```bash
# Fast CPU smoke test
.venv/bin/python train_custom.py --smoke-test

# Full leave-one-speaker-out evaluation (11 speaker folds, 80 epochs each)
.venv/bin/python train_custom.py --epochs 80 --batch-size 32 --num-workers 0 --lr 0.02 --bf16

# Final model trained on all speakers, then ONNX + TFLite export
.venv/bin/python train_custom.py --train-all --epochs 80 --batch-size 32 --num-workers 0 --lr 0.02 --bf16
.venv/bin/python export_models.py --checkpoint checkpoints/final_all.pt --results-dir results

# Predict top-3 classes with the tuned confidence threshold (0.59)
.venv/bin/python predict_wav.py --wav path/to/clip.wav --threshold 0.59
```

Useful options: `--speaker o08ea` / `--folds o08ea,c12zc` to run selected LOSO
folds, `--tau {1,1.5,2,3,6,8}`, `--epochs`, `--batch-size`, `--num-workers`,
`--device`, `--threads`, `--bf16`, `--noise-dir`, and `--threshold` in
`predict_wav.py`.

Outputs:

- `results/`: `metrics.json`, `confusion_matrix.csv/png`,
  `out_of_fold_predictions.csv`, `labels.json`, per-fold metrics.
- `checkpoints/`: best checkpoint per speaker fold (`fold_<speaker>.pt`) and the
  final all-speaker model (`final_all.pt`).
- `exports/`: `bcresnet19.onnx`, `bcresnet19.tflite`, `labels.json`,
  `export_manifest.json`, `metrics.json`, confusion matrix artifacts.
- `EXPORT.md`: inference contract, tensor shapes/dtypes, normalization, mel
  parameters, threshold behavior and Flutter/Kotlin integration guidance.

`train_custom.py` validates the loader (sorted class folder ordering,
1,450 WAVs, 48,000 samples each, 11 speakers, manifest consistency) before
training and uses `soundfile` for decoding. Reported metrics are always on
speaker-disjoint LOSO folds; a deterministic hash-based 10% validation split of
the training speakers is used only for checkpoint selection.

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