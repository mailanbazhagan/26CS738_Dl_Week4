# Lab 04 – Beyond the Perceptron: Exploring the Power of MLPs

**Name:** Kada Lekhya Manaswi
**Roll No:** CB.SC.P2CSE26009
**Framework:** TensorFlow/Keras (seed 42)

## Contents
- `Lab_04.ipynb` – complete notebook with all outputs
- `results/` – saved plots and CSV result tables

## Implementation
**Phase 1 – XOR:** Perceptron (2→1) and MLPs 2→2→1, 2→4→1, 2→8→1, 2→8→64→1
(tanh hidden, sigmoid output, BCE, Adam). Decision boundaries, loss curves,
learning-rate/epoch tests on the Perceptron, and 5 random initialisations.

**Phase 2 – Moons & Circles:** Logistic Regression baseline vs MLPs
A (2→4→1), B (2→8→1), C (2→8→8→1), D (2→32→32→1) with ReLU. Decision
boundaries and train/test accuracy.

**Phase 3 – Digits (load_digits, 8×8):** flattened to 64 features, scaled to
[0, 1], stratified 64/16/20 train/val/test split. Logistic Regression vs
MLP 64→128→256→10 (43,914 parameters). Accuracy, macro precision/recall/F1,
confusion matrix, correct/incorrect examples.

**Exercise 4 – Capacity:** hidden layers [8], [64], [128, 64], [256, 128, 64];
recorded parameters, train/val/test accuracy, losses and time. Regularisation:
dropout 0.3 and early stopping on the largest model.

## Key Observations
- The Perceptron is stuck at ≤ 75% on XOR (loss ≈ 0.69) regardless of
  learning rate or epochs; every MLP with a hidden layer reached 100%.
- Logistic Regression: ~85% on Moons, ~47% on Circles. MLPs: [__]–[__].
- Bigger/deeper networks did not consistently improve test accuracy and
  showed overfitting (validation loss rising).
- Digits: MLP [__] vs Logistic Regression 0.961 test accuracy. Most confused
  digits: [__].
- Dropout and early stopping reduced overfitting in the largest model.

## AI Assistance
I used Claude (AI assistant) to help write the code step by step. I ran every
cell myself, checked the trainable-parameter counts by hand, and verified
predictions against the true labels in the tables and plots.