# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Course:** 26CS738 – Deep Learning  
**Laboratory:** Week 4  
**Student Name:** Meghavarshini S A  
**University Roll Number:** CB.SC.P2CSE26018
**Programme:** M.Tech – Computer Science and Engineering

## Overview

This laboratory explores the working and capabilities of Multi-Layer Perceptrons (MLPs). The experiments demonstrate how hidden layers and nonlinear activation functions help neural networks learn complex patterns that a single-layer perceptron cannot classify. Different datasets and network architectures are used to study decision boundaries, classification performance, model capacity and generalisation.

## Implementation and Exercises

The notebook `Lab\_04.ipynb` includes the following experiments:

### Exercise 1 – Learning the XOR Problem

The XOR dataset was used to compare a single linear model with MLPs containing different numbers of hidden neurons.

* Implemented a linear model and MLP models with 2, 4 and 8 hidden neurons.
* Compared their predictions and decision boundaries.
* Tested different random initialisations to observe their effect on learning.

**Analysis:** XOR is not linearly separable. Therefore, a single linear layer cannot correctly classify all four input combinations. An MLP with a nonlinear activation function can learn the required decision boundary. Increasing hidden neurons provides more capacity, while different initialisations can lead to variations in training results.

### Exercise 2 – Learning Nonlinear Decision Boundaries

Two synthetic datasets, Two Moons and Circles, were generated to examine how different models classify nonlinear patterns.

* Compared Logistic Regression with multiple MLP architectures.
* Tested networks with different hidden-layer sizes and depths.
* Visualised the decision boundaries and compared training and testing accuracy.

**Analysis:** Logistic Regression is a linear classifier, so it cannot represent all the curved patterns in these datasets. MLPs can learn more flexible decision boundaries through hidden layers and nonlinear activations. However, a larger network does not always guarantee better test performance.

### Exercise 3 – Handwritten Digit Classification

The Scikit-learn Digits dataset was used to classify handwritten digits from 0 to 9.

* Converted each 8 × 8 image into 64 input features.
* Compared Logistic Regression with an MLP containing 128 and 64 hidden neurons.
* Evaluated the models using accuracy, precision, recall and F1-score.
* Generated a confusion matrix and examined correctly and incorrectly classified samples.

**Analysis:** The MLP learns relationships between pixel features to distinguish different digits. The confusion matrix helps identify which digits are frequently misclassified. Accuracy provides an overall performance measure, while precision, recall and F1-score provide additional information about classification performance.

### Exercise 4 – Model Capacity and Generalisation

Different MLP architectures were compared to understand how network size affects learning and performance.

* Evaluated architectures with hidden layers `\[8]`, `\[64]`, `\[128, 64]` and `\[256, 128, 64]`.
* Compared the number of parameters, training accuracy, validation accuracy and test accuracy.
* Examined training and validation loss curves.
* Investigated the effect of training with only 25% of the available training data.
* Applied L2 regularisation using weight decay and compared its effect.

**Analysis:** Increasing the number of hidden neurons and layers increases model capacity. However, a complex model may overfit the training data and perform less effectively on unseen data. Training with fewer samples can affect generalisation. L2 regularisation helps control large weights and can reduce overfitting.

## Key Observations

* A single linear layer is insufficient for solving the XOR problem.
* Nonlinear activation functions allow MLPs to learn complex decision boundaries.
* Model architecture influences classification performance.
* Training and validation loss curves help identify possible overfitting.
* Confusion matrices provide a detailed view of classification errors.
* Increasing model capacity does not always improve generalisation.
* Reducing the training dataset can affect the model's ability to learn patterns.
* L2 regularisation helps control model complexity.

## Experimental Setup

The experiments were implemented using Python and PyTorch. NumPy and Pandas were used for data handling, Matplotlib for visualisation, and Scikit-learn for dataset generation, preprocessing and evaluation.

The XOR, Two Moons and Circles datasets were used for the first two exercises. The Digits dataset was used for handwritten digit classification. A random seed of 42 was used for reproducibility.

ReLU was used as the hidden-layer activation function. Binary classification used `BCEWithLogitsLoss`, while multiclass classification used `CrossEntropyLoss`. The Adam optimiser was used to train the MLP models.

## Files Included

* `Lab\_04.ipynb` – Contains the implementation of all four exercises, experimental outputs, plots and written answers.
* `README.md` – Provides an overview of the laboratory work and its observations.
* `results/` – Stores generated plots and experiment-related output files.

## How to Run

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib scikit-learn torch

Run all notebook cells sequentially from beginning to end. Review the generated plots, evaluation metrics and experimental results.

## Conclusion

Through these four exercises, I understood how Multi-Layer Perceptrons overcome the limitations of single-layer perceptrons. The experiments demonstrated the importance of hidden layers, nonlinear activation functions, model capacity and regularisation. I also learned that selecting a suitable network architecture and evaluating performance on unseen data are important for building models that generalise effectively.

## AI Coding Assistant Disclosure

An AI coding assistant was used for guidance in organising the notebook, understanding MLP concepts, and developing and debugging parts of the implementation. The code, experimental outputs and explanations were reviewed as part of the laboratory work.

