# Deep Learning Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Course:** 26CS738 – Deep Learning  
**Framework:** PyTorch  
**Language:** Python

## Overview

This lab explores how Multi-Layer Perceptrons (MLPs) learn nonlinear decision boundaries and how model capacity affects classification performance and generalisation. The experiments use synthetic datasets and the handwritten digits dataset from Scikit-learn.

## Objectives

- Demonstrate why a single-layer perceptron cannot learn the XOR function.
- Study how hidden layers and nonlinear activation functions help MLPs learn complex decision boundaries.
- Compare Logistic Regression and MLP models on nonlinear datasets.
- Perform handwritten digit classification using Logistic Regression and an MLP.
- Investigate the effect of model capacity on training, validation and test performance.

## Exercises

### Exercise 1 – XOR Classification

- Trained a single-layer perceptron on the XOR dataset.
- Built MLP models with 2, 4 and 8 hidden neurons.
- Compared their loss and accuracy.
- Visualised the learned decision boundaries.

**Key result:** The single-layer model could not learn XOR because XOR is not linearly separable. MLP models with nonlinear hidden activations learned the XOR mapping.

### Exercise 2 – Nonlinear Decision Boundaries

Datasets:
- `make_moons()`
- `make_circles()`

Models:
- Logistic Regression baseline
- MLP architectures: `2-4-1`, `2-8-1`, `2-8-8-1` and `2-32-32-1`

**Selected test results:**

| Dataset | Model | Test accuracy |
|---|---|---:|
| Moons | Logistic Regression | 92.00% |
| Moons | MLP 2-8-8-1 | 99.00% |
| Circles | Logistic Regression | 48.00% |
| Circles | MLP 2-32-32-1 | 99.00% |

Decision boundaries were visualised to compare linear and nonlinear classification.

### Exercise 3 – Handwritten Digit Classification

- Dataset: Scikit-learn `load_digits()`
- Samples: 1,797
- Features per sample: 64 (8 × 8 image flattened)
- Classes: 10 (digits 0–9)
- Train/test split: 80% / 20%, stratified
- Feature scaling: `StandardScaler`

Models:
- Logistic Regression: `64 → 10`
- MLP: `64 → 128 → 64 → 10`, using ReLU hidden activations

**Test results:**

| Metric | Logistic Regression | MLP |
|---|---:|---:|
| Accuracy | 96.11% | 96.67% |
| Macro precision | 96.14% | 96.76% |
| Macro recall | 96.10% | 96.65% |
| Macro F1-score | 96.10% | 96.64% |

The MLP confusion matrix and examples of correct and incorrect predictions were also examined.

### Exercise 4 – Model Capacity and Generalisation

The training data was further split into training and validation sets. The original test set was retained for final evaluation.

| Architecture | Training accuracy | Validation accuracy | Test accuracy | Parameters |
|---|---:|---:|---:|---:|
| MLP 8 | 61.97% | 62.50% | 61.94% | 610 |
| MLP 64 | 94.52% | 93.06% | 92.78% | 4,810 |
| MLP 128-64 | 99.22% | 96.53% | 95.56% | 17,226 |
| MLP 256-128-64 | 100.00% | 97.57% | 96.67% | 58,442 |

The experiment compared training loss, accuracy, parameter count and training time. The largest architecture achieved the highest test accuracy, while also requiring the most parameters and training time.

## Requirements

Install the required Python packages:

```bash
pip install torch scikit-learn matplotlib pandas numpy
```

## How to Run

1. Open `Lab_04.ipynb` in Jupyter Notebook or JupyterLab.
2. Ensure the required packages are installed.
3. Select the Python kernel for the environment containing PyTorch.
4. Run the notebook cells from top to bottom.
5. Review the printed metrics, plots and observations.

## Files

Suggested submission structure:

```text
Lab_4/
├── README.md
├── Lab_04.ipynb
└── results/
    ├── decision_boundaries/
    ├── confusion_matrices/
    └── accuracy_and_loss_plots/
```

Keep generated result images in the `results/` folder if they are saved separately. If the plots are already embedded in the notebook, a separate image folder may not be necessary.

## Conclusion

The experiments show that a single linear decision boundary is insufficient for problems such as XOR and concentric circles. MLPs with nonlinear activation functions can learn more complex patterns. On the handwritten digits dataset, the MLP slightly outperformed Logistic Regression. The model-capacity experiment also showed that increasing capacity improved test performance in these runs, but increased the number of parameters and training time.

## References

- PyTorch documentation: https://pytorch.org/docs/stable/index.html
- Scikit-learn `load_digits`: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- Scikit-learn `make_moons` and `make_circles`: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html
- Scikit-learn model evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html

## AI Assistance Disclosure

AI assistance was used for learning support, code explanations, debugging guidance and help interpreting experimental results. The experiments were run and the outputs were reviewed in the notebook by the student. The student should verify the final notebook and ensure that this disclosure accurately reflects the assistance used.
