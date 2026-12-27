# Lab 04 – Beyond the Perceptron: Exploring the Power of MLPs

**Name:** Anand Ganta  
**Roll No:** CB.SC.P2CSE26005  
**Course:** 26CS738 – Deep Learning  
**Programme:** M.Tech Computer Science and Engineering  
**Framework:** PyTorch 2.16.0+cpu (seed 42)  
**Device:** CPU

## Contents
- `Lab_04.ipynb` – complete notebook containing implementations, experiments, outputs, tables and visualisations.
- `results` – various visualizations, results tables images, graph plots.

## Implementation

**Exercise 1 – XOR Problem:** Single-layer Perceptron (2→1) compared with MLPs (2→2→1, 2→4→1 and 2→8→1). Used Tanh hidden activation, BCEWithLogitsLoss and Adam optimiser. Evaluated predictions, classification accuracy, training loss and decision boundaries.

**Exercise 2 – Moons & Circles:** Logistic Regression baseline compared with MLPs (2→4→1), (2→8→1), (2→8→8→1) and (2→32→32→1). Used ReLU activation and evaluated test accuracy on Two Moons and Concentric Circles datasets. Included training-loss curves, accuracy comparisons and decision-boundary visualisations.

**Exercise 3 – Handwritten Digit Recognition:** Used Scikit-learn's `load_digits()` dataset containing 1,797 handwritten digit images of size 8×8. Flattened images into 64 features and normalised pixel values to [0, 1]. Used a stratified 80/20 train/test split. Compared Logistic Regression with an MLP (64→128→64→10). Evaluated accuracy, macro precision, macro recall, macro F1-score, confusion matrices and correctly/incorrectly classified examples.

**Exercise 4 – Model Capacity, Overfitting & Generalisation:** Compared MLP architectures with hidden layers [8], [64], [128, 64] and [256, 128, 64]. Recorded trainable parameters, training/test accuracy, losses and execution time. Investigated dropout (0.3), L2 regularisation (weight decay) and early stopping using validation data.

## Key Observations

- **XOR:** The single-layer Perceptron achieved 50% accuracy with a loss of approximately 0.6931. The MLP with 2 hidden neurons also achieved 50%, while configurations with 4 and 8 hidden neurons achieved 100% accuracy.
- **Moons & Circles:** Logistic Regression achieved 85% on Two Moons and 42% on Concentric Circles. MLP test accuracy ranged from 86% to 98% on Two Moons and 95% to 97% on Concentric Circles.
- **Digits:** Logistic Regression achieved 95.56% test accuracy, while the MLP achieved 94.17%. Logistic Regression performed slightly better in this experiment.
- **Model Capacity:** Increasing model size improved training accuracy, but did not guarantee an equivalent improvement in test performance. The largest architecture achieved 100% training accuracy and 98.06% test accuracy.
- **Regularisation:** Dropout, L2 regularisation and early stopping were investigated. The combined configuration triggered early stopping at epoch 55.

## AI Assistance

I used ChatGPT (AI assistant) as a learning and coding aid to understand concepts, organise the notebook and develop parts of the implementation step by step. I executed the notebook, reviewed the outputs and visualisations, and am responsible for understanding and explaining the submitted work.
