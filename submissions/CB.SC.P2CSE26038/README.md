# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Student Name:** Mohammad Liyakat Ali  
**University Roll Number:** CB.SC.P2CSE26038
**Laboratory:** Lab 04
**Course:** 26CS738 – Deep Learning  
**Programme:** M.Tech. CSE

## Overview

This submission investigates the representational capability of Multi-Layer Perceptrons (MLPs) through four experiments: XOR classification, nonlinear synthetic datasets, handwritten digit recognition, and model-capacity/generalisation analysis.

## Implementation

- **Framework:** PyTorch 2.16.0 + CPU
- **Supporting libraries:** Scikit-learn 1.10.0, NumPy 2.5.4, Matplotlib 3.11.2, Pandas
- **Random seed:** 42
- **Optimiser:** Adam
- **Binary loss:** Binary Cross-Entropy with Logits
- **Multiclass loss:** Cross-Entropy
- **Hidden activations:** Tanh for XOR MLPs; ReLU for synthetic-data and digit MLPs
- **Digit batch size:** 64
- **Digit split:** Stratified 60% training, 15% validation and 25% testing
- **Preprocessing:** StandardScaler fitted on training data only; digit intensities divided by 16 before standardisation
- **Early stopping:** Validation loss with patience of 18 for digit recognition and 20 for model capacity experiments

### Training hyperparameters

| Experiment | Learning rate | Maximum epochs |
|---|---:|---:|
| XOR | 0.03 | 2500 |
| Moons and Circles | 0.01 | 220 |
| Digit recognition | 0.001 | 120 |
| Model capacity | 0.001 | 150 |

## Experiment results

### Exercise 1 – XOR

| Model | Hidden neurons | Predictions | Accuracy |
|---|---:|---|---:|
| Single-layer | 0 | [1, 1, 1, 1] | 50.00% |
| MLP-2 | 2 | [0, 1, 1, 0] | 100.00% |
| MLP-4 | 4 | [0, 1, 1, 0] | 100.00% |
| MLP-8 | 8 | [0, 1, 1, 0] | 100.00% |

The single-layer model is limited to a linear decision boundary and cannot represent XOR. Each nonlinear hidden-layer model correctly represents the four XOR observations in this run.

### Exercise 2 – Nonlinear datasets

| Dataset | Model | Training accuracy | Test accuracy |
|---|---|---:|---:|
| Moons | Logistic Regression | 86.86% | 90.29% |
| Moons | MLP A (2–4–1) | 86.67% | 90.29% |
| Moons | MLP B (2–8–1) | 90.48% | 91.43% |
| Moons | MLP C (2–8–8–1) | 95.05% | 98.29% |
| Moons | MLP D (2–32–32–1) | 95.43% | 98.29% |
| Circles | Logistic Regression | 53.14% | 44.57% |
| Circles | MLP A (2–4–1) | 97.33% | 99.43% |
| Circles | MLP B (2–8–1) | 100.00% | 100.00% |
| Circles | MLP C (2–8–8–1) | 100.00% | 100.00% |
| Circles | MLP D (2–32–32–1) | 100.00% | 100.00% |

### Exercise 3 – Handwritten digit recognition

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 97.33% | 0.9740 | 0.9731 | 0.9733 |
| MLP (128, 64) | 97.11% | 0.9719 | 0.9708 | 0.9708 |

The MLP achieved 97.11% test accuracy on the stratified test set. Logistic Regression was slightly higher on this split, showing that additional nonlinear capacity does not guarantee a better result on every dataset. The most frequent confusion was actual digit 8 predicted as 1 (three examples), followed by actual digit 5 predicted as 9 (two examples).

### Exercise 4 – Model capacity and generalisation

| Experiment | Hidden layers | Trainable parameters | Training accuracy | Validation accuracy | Test accuracy |
|---|---|---:|---:|---:|---:|
| A | 8 | 610 | 99.54% | 95.93% | 95.11% |
| B | 64 | 4,810 | 100.00% | 96.67% | 97.56% |
| C | 128, 64 | 17,226 | 100.00% | 96.30% | 97.11% |
| D | 256, 128, 64 | 58,442 | 100.00% | 97.04% | 97.33% |

The largest network did not obtain the highest test accuracy. The training/validation gap illustrates why model capacity must be evaluated together with generalisation. Validation-loss-based checkpoint selection was used as an early-stopping strategy.

## Files

- `Lab_04.ipynb` – Complete implementation, analysis, decision-boundary plots, digit visualisations, confusion matrices, loss curves and final reflection.
- `results/` – Generated plots and CSV files containing the experimental results.

## AI-assistance disclosure

I used ChatGPT to get a greater understanding of the concepts, draft explanatory text and debug code to make it more efficient and understandable.
