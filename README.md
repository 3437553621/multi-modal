# Multi-Modal Object Classification

PyTorch implementation for multi-modal image classification on the MMC dataset. The current solution uses a ConvNeXt-Tiny + ResNet34 + ResNet18 fusion backbone and reports a best accuracy of `92.4%`.

## Highlights

- Multi-modal input: `color`, `depth`, `infrared`
- Fusion model with SE attention
- Supports single-model inference and ensemble inference
- Training strategy includes Mixup/CutMix and cosine annealing

## Project Structure

```text
.
|-- dataset/
|-- models/
|-- utils/
|-- train.py
|-- Inference.py
|-- Inference_ensemble.py
`-- split_folds.py
```

## Dataset

Dataset name: `MMC (Multi-Modal Object Classification)`

Expected directory structure:

```text
MMC/
|-- train_2k/
|   |-- color/
|   |-- depth/
|   |-- infrared/
|   |-- train_labels.txt
|   |-- new_train_labels.txt
|   `-- val_labels.txt
`-- test_1k/
    |-- color/
    |-- depth/
    `-- infrared/
```

## Installation

```bash
pip install torch torchvision numpy tqdm scikit-learn pandas pillow
```

Or use `pipenv`:

```bash
pipenv install
```

## Training

```bash
python train.py --root MMC/train_2k --output_file checkpoints/run1
```

## Inference

Single checkpoint:

```bash
python Inference.py --root MMC/test_1k --checkpoint checkpoints/best_model.pth --save submission.csv
```

Ensemble checkpoints:

```bash
python Inference_ensemble.py --root MMC/test_1k --checkpoints checkpoints/fold0.pth checkpoints/fold1.pth checkpoints/fold2.pth checkpoints/fold3.pth checkpoints/fold4.pth --save submission.csv
```

## Notes

- Trained weights, logs, IDE files, and generated submissions are not included in this repository.
- If you want to reproduce the reported result, place your own checkpoints locally before running inference.
