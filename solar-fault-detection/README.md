# ☀️ Solar Panel Fault Detection

Thermal-image diagnosis of photovoltaic (PV) modules with transfer learning and **uncertainty-aware referral**: when the model is unsure, the case is sent to a human inspector instead of being auto-classified.

![Demo UI](assets/screenshot.png)

## Highlights

- Classifies thermal images of PV modules into **12 classes** (healthy + 11 fault types).
- Fine-tuned **MobileNetV3-Small** (transfer learning).
- **MC Dropout** (20 stochastic passes) gives a predictive-entropy uncertainty score.
- Predictions above a validation-chosen entropy threshold are **referred for manual inspection**.
- Gradio web UI with one-click examples and out-of-distribution (random noise) check.

## Try it

| Notebook | Description | Open |
|---|---|---|
| `01_training.ipynb` | Training, evaluation, threshold selection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/solar-fault-detection/blob/main/notebooks/01_training.ipynb) |
| `02_demo.ipynb` | Demo only, no training or dataset download needed | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/solar-fault-detection/blob/main/notebooks/02_demo.ipynb) |

For the quickest start, open the demo notebook in Colab and choose **Runtime > Run all**. It loads the trained weights from the `model/` folder in this repo.

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/solar-fault-detection.git
cd solar-fault-detection
pip install -r requirements.txt
jupyter notebook notebooks/02_demo.ipynb
```

## Results

| Metric | Value |
|---|---|
| Test accuracy | [XX.X %] |
| Macro F1 | [X.XX] |
| Reject threshold (entropy) | [0.060] |
| Accuracy on auto-accepted cases | [XX.X %] |
| Fraction referred to inspector | [XX %] |

*(Fill in from your training notebook. Add a confusion matrix image in `assets/` if you like.)*

## How uncertainty referral works

1. The image is passed through the network 20 times with dropout active (MC Dropout).
2. The softmax outputs are averaged and the **entropy** of the result is computed.
3. If entropy is **at or below** the threshold, the prediction is auto-accepted.
4. If entropy is **above** the threshold, the case is flagged for manual inspection.

The threshold was chosen on the validation set.

## Model details

| | |
|---|---|
| Architecture | MobileNetV3-Small (ImageNet pretrained, fine-tuned) |
| Input size | 112 × 112 px (originals are 24 × 40 px) |
| Classes | No-Anomaly, Cell, Cell-Multi, Cracking, Diode, Diode-Multi, Hot-Spot, Hot-Spot-Multi, Offline-Module, Shadowing, Soiling, Vegetation |
| Uncertainty | MC Dropout, 20 passes, predictive entropy |

> `MAIN_ARCH` and `IMG` in the demo notebook must match the values used in training, otherwise the weights will not load.

## Dataset

This project uses the **InfraredSolarModules** dataset (Raptor Maps). The dataset is not included in this repo; the training notebook downloads it. The example images in `demo_images/` are samples from it. Please see the dataset's repository for its license and citation terms: https://github.com/RaptorMaps/InfraredSolarModules

## Repo contents

- `notebooks/`: training and demo notebooks
- `model/`: trained weights (`model.pt`), class names (`classes.json`), reject threshold (`threshold.npy`)
- `demo_images/`: one held-out test image per class for the example gallery
- `assets/`: README images

## License

Code is released under the MIT License (see `LICENSE`). The dataset is covered by its own license.
