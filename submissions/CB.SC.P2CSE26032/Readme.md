# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Course:** 26CS738 – Deep Learning  
**Programme:** M.Tech. CSE  
**Laboratory:** Lab 04  
**Student:** Yuvraj Singh  
**Roll No.:** CB.SC.P2CSE26032  

## Overview

This laboratory explores how a Multi-Layer Perceptron (MLP) overcomes the limitations of a single-layer Perceptron by using hidden layers and nonlinear activation functions. The experiments cover XOR classification, nonlinear synthetic datasets, handwritten digit recognition, and the effect of model capacity on generalisation.

The implementation uses **PyTorch** for neural-network models and **Scikit-learn** for dataset generation, Logistic Regression baselines, preprocessing, data splitting, and evaluation.

## Laboratory Exercises

### Exercise 1 – XOR Classification
- Implement a single-layer linear model for XOR.
- Train MLPs with one hidden layer containing 2, 4, and 8 neurons.
- Compare predictions and accuracy, visualise decision boundaries, and explain why XOR is not linearly separable.

### Exercise 2 – Nonlinear Decision Boundaries
- Generate and visualise the Two Moons and Concentric Circles datasets.
- Split each dataset into training and testing sets.
- Compare Logistic Regression with these MLP architectures:
  - MLP A: `2 → 4 → 1`
  - MLP B: `2 → 8 → 1`
  - MLP C: `2 → 8 → 8 → 1`
  - MLP D: `2 → 32 → 32 → 1`
- Plot decision boundaries and compare training and testing performance.

### Exercise 3 – Handwritten Digit Recognition
- Use Scikit-learn's `load_digits()` dataset.
- Inspect and visualise handwritten digit images.
- Flatten each 8 × 8 image into 64 features and scale pixel values.
- Use stratified training, validation, and testing splits.
- Compare Logistic Regression with an MLP:
  - Input: 64 features
  - Hidden layer 1: 128 neurons with ReLU
  - Hidden layer 2: 64 neurons with ReLU
  - Output: 10 classes
- Evaluate accuracy, macro precision, macro recall, macro F1-score, and confusion matrices.
- Display correctly and incorrectly classified examples.

### Exercise 4 – Model Capacity, Overfitting and Generalisation

| Experiment | Hidden-layer configuration |
|---|---|
| A | 1 layer: 8 neurons |
| B | 1 layer: 64 neurons |
| C | 2 layers: 128, 64 neurons |
| D | 3 layers: 256, 128, 64 neurons |

Record trainable parameters, training accuracy, validation accuracy, test accuracy, training loss, validation loss, and training time. An additional weight-decay experiment investigates regularisation.

## Requirements

Install the required Python packages:

```bash
pip install numpy pandas matplotlib scikit-learn torch
```

Python 3 and Jupyter Notebook, JupyterLab, or Google Colab are recommended. A CUDA-enabled GPU is optional; the notebook automatically selects CUDA when available and otherwise runs on CPU.

## How to Run

1. Open `Lab_04.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
2. Install the dependencies listed above if they are not already available.
3. Select a Python 3 kernel/runtime.
4. Run the notebook cells in order, from top to bottom.
5. Review the generated tables, metrics, plots, and analysis.
6. Complete the final reflection using the results from your own execution.

The notebook uses random seed `42` for reproducibility. Results and training times may vary with software versions, hardware, and execution environment.

## Files

```text
CB.SC.P2CSE26032/
├── README.md
└── Lab_04.ipynb
```

## Key Concepts

- Linear separability and the XOR problem
- Multi-Layer Perceptrons and hidden layers
- ReLU activation function
- Nonlinear decision boundaries
- Multiclass classification
- Training, validation, and testing
- Accuracy, precision, recall, and F1-score
- Confusion matrix
- Model capacity, overfitting, and generalisation
- Weight-decay regularisation

## References

- Lab 04 handout: *Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons*
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

## AI-Assistance Disclosure

AI assistance was used to help structure and draft parts of the notebook and this README. The implementation and results should be reviewed and verified by the student. The student is responsible for understanding the code, experiments, and observations and for explaining them during the individual evaluation.
