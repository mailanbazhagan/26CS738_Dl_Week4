# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Course:** 26CS738 – Deep Learning  
**Laboratory:** Week 4  
**Student Name:** Mahalingam S  
**University Roll Number:** CB.SC.P2CSE26016

## Overview

In this laboratory exercise, I explored how a Multi-Layer Perceptron (MLP) can learn nonlinear relationships that a single-layer model cannot represent. I started with XOR, investigated decision boundaries on Two Moons and Circles, and applied an MLP to handwritten digit recognition. I also compared networks of different sizes to understand model capacity and generalisation. The implementation uses PyTorch, with Scikit-learn for datasets, baselines and evaluation.

## Implementation

The notebook `Lab_04.ipynb` contains the following work:

1. **Exercise 1 – XOR:** Compared a single linear output layer with MLPs containing 2, 4 and 8 hidden neurons. I examined predictions, plotted decision boundaries and investigated different initialisations. XOR is evaluated on its four input combinations.
2. **Exercise 2 – Nonlinear decision boundaries:** Generated Two Moons and Circles datasets and compared Logistic Regression with four MLP configurations: 2 → 4 → 1, 2 → 8 → 1, 2 → 8 → 8 → 1 and 2 → 32 → 32 → 1. I compared training and testing accuracy and visualised the learned boundaries.
3. **Exercise 3 – Handwritten digit recognition:** Used the Scikit-learn digits dataset to classify digits 0–9. I compared Logistic Regression with an MLP using 64 inputs, hidden layers of 128 and 64 neurons, and 10 output logits. The notebook reports accuracy, macro precision, recall and F1-score, confusion matrices and examples of correct and incorrect predictions.
4. **Exercise 4 – Model capacity and generalisation:** Compared four hidden-layer configurations: [8], [64], [128, 64] and [256, 128, 64]. I recorded parameter counts, training, validation and test accuracy, losses and training time. I also investigated the effect of using 25% of the training data.
5. **Experimental analysis:** Included answers to the analysis questions, observations, conclusions and a final reflection on the strengths and limitations of MLPs.

## Key Learning Points

- XOR cannot be separated correctly by a single linear decision boundary. Hidden layers with nonlinear activations allow the network to represent more flexible boundaries.
- Logistic Regression provides a useful linear baseline for comparing nonlinear models on Moons and Circles.
- Increasing width or depth increases model capacity, but does not guarantee better performance on unseen data.
- Training and validation loss curves help identify possible overfitting. Validation loss is used to select the best checkpoint when a validation set is supplied.
- Confusion matrices and misclassified digit examples help explain errors that overall accuracy alone does not reveal.
- Training on a smaller subset provides a way to investigate the effect of data availability on generalisation.

## Dataset and Experimental Setup

The XOR, Moons and Circles datasets are synthetic. The digits dataset contains 8 × 8 grayscale images, flattened into 64 features and scaled by dividing pixel values by 16. The digit dataset uses a stratified 70:15:15 training, validation and test split.

The main random seed is 42. Hidden layers use ReLU and output layers return logits. Binary models use `BCEWithLogitsLoss`, while digit models use `CrossEntropyLoss` with integer class labels. Adam is used for MLP training. The main digit MLP uses a learning rate of 0.001, batch size 32 and 60 epochs. The notebook documents the settings for the other experiments.

## Files

- `Lab_04.ipynb` – notebook containing the implementation, plots, evaluation and written analysis.
- `README.md` – this file, which provides an overview of the submission.
- `results/` – generated plots and experiment comparison files. Available files depend on the executed experiments and predictions.

## How to Run

Install the required packages:

```bash
pip install jupyter numpy pandas matplotlib scikit-learn torch
```

Open the notebook from the student submission folder:

```bash
jupyter notebook Lab_04.ipynb
```

Run all cells from top to bottom and save the notebook with its outputs. The notebook creates the `results/` directory automatically. Training time may vary across machines. Review the generated results before submission.

## AI Coding Assistant Disclosure

I used an AI coding assistant for help with organising the notebook, drafting and debugging parts of the PyTorch implementation, and understanding the explanations of MLPs and decision boundaries. I am responsible for reviewing the code, running the notebook, checking the outputs and understanding the mathematical concepts and experimental results included in this submission.
