# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Course:** 26CS738 – Deep Learning  
**Programme:** M.Tech. CSE  
**Laboratory:** Lab 04  
**Student:** Sree Hari R  
**Roll No.:** CB.SC.P2CSE26033  
**Framework:** TensorFlow / Keras  

## Overview

This laboratory investigates how a Multi-Layer Perceptron (MLP) overcomes the limitations of a single-layer Perceptron using hidden layers and nonlinear activation functions. The four exercises cover XOR classification, nonlinear decision boundaries, handwritten digit recognition, and model capacity, overfitting and generalisation.

## Laboratory Exercises

### Exercise 1 – XOR Classification
- Train a single-layer linear model on XOR.
- Train MLPs with one hidden layer containing 2, 4 and 8 neurons.
- Compare predictions and classification performance.
- Visualise the learned decision boundaries and answer the analysis questions.

### Exercise 2 – Nonlinear Decision Boundaries
- Generate the Two Moons and Concentric Circles datasets.
- Compare Logistic Regression with MLPs: `2 → 4 → 1`, `2 → 8 → 1`, `2 → 8 → 8 → 1`, and `2 → 32 → 32 → 1`.
- Compare training/testing performance and plot decision boundaries.

### Exercise 3 – Handwritten Digit Recognition
- Use Scikit-learn's `load_digits()` dataset.
- Flatten 8 × 8 images into 64 features and normalise pixel values.
- Use stratified training, validation and testing splits.
- Compare Logistic Regression with a TensorFlow/Keras MLP using 128 and 64 ReLU hidden units.
- Report accuracy, macro precision, recall and F1-score, confusion matrix, and correctly/incorrectly classified examples.

### Exercise 4 – Model Capacity, Overfitting and Generalisation

| Experiment | Hidden-layer configuration |
|---|---|
| A | 1 layer: 8 neurons |
| B | 1 layer: 64 neurons |
| C | 2 layers: 128, 64 neurons |
| D | 3 layers: 256, 128, 64 neurons |

Compare trainable parameters, training/validation/test performance, losses and training time. The notebook also investigates regularisation and early stopping.

## Requirements

Recommended environment: Python 3.10–3.12, TensorFlow 2.x, Scikit-learn, NumPy, pandas and Matplotlib.

Install dependencies:

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib
```

## How to Run

1. Open `Lab_04.ipynb` in Jupyter Notebook, JupyterLab or Google Colab.
2. Select a Python 3 kernel/runtime.
3. Install the dependencies listed above.
4. Read the short explanation before each code cell, then run all notebook cells sequentially from top to bottom.
5. Inspect the generated tables, evaluation metrics and plots in `results/`.
6. Review the analysis and final reflection using the actual results produced by your run.

The notebook uses a fixed random seed for reproducibility. Results and training times may vary slightly with TensorFlow version, hardware and execution environment. Execute all cells before submission so that the notebook contains the outputs from your run.

## Folder Structure

```text
CB.SC.P2CSE26033/
├── README.md
├── Lab_04.ipynb
└── results/
    ├── xor_boundary.png
    ├── moons_boundary.png
    ├── circles_boundary.png
    ├── confusion_matrix.png
    └── experiment_results.csv
```

The notebook writes generated plots and result files into `results/`. Some additional plots may also be produced.

## References

- Lab 04 handout: *Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons*, 26CS738 – Deep Learning.
- TensorFlow/Keras documentation: https://www.tensorflow.org/guide/keras
- Scikit-learn documentation: https://scikit-learn.org/stable/

## AI-Assistance Disclosure

ChatGPT was used to assist with notebook structure, implementation code and explanatory text.
