# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

- **Course:** 26CS738 – Deep Learning (M.Tech. CSE)
- **Student:** Pragadeeswaran D
- **Roll number:** CB.SC.P2CSE26023
- **Framework:** TensorFlow 2.22 / Keras 3.16 (CPU), scikit-learn 1.9.1 for datasets, splits, baselines and metrics

## Contents

| File | Description |
|---|---|
| `Lab_04.ipynb` | Executed notebook: all four exercises, analysis, observations, reflection, AI disclosure |
| `results/` | Saved plots and result tables (listed below) |

## What was done

1. **XOR** – single-layer model vs. MLPs with 2, 4 and 8 tanh hidden units; learning-rate/epoch sweep; linear-activation check; 20-seed initialisation study.
2. **Moons and Circles** – Logistic Regression baseline and MLP A (2-4-1), B (2-8-1), C (2-8-8-1), D (2-32-32-1) with decision boundaries and train/test comparison.
3. **Digits** – Logistic Regression vs. MLP 64-128-64-10: accuracy, macro precision/recall/F1, confusion matrices, correct and misclassified examples.
4. **Capacity and generalisation** – four architectures (8 / 64 / 128-64 / 256-128-64), learning curves, and a regularisation study (dropout, L2, early stopping, 20 % data subset).

## Key results (seed 42, single run)

| Experiment | Result |
|---|---|
| XOR, single layer | accuracy 0.50, loss = ln 2 for every learning rate / epoch setting |
| XOR, MLP 2-h-1 (tanh) | success over 20 seeds: h = 2 → 9/20, h = 4 → 19/20, h = 8 → 20/20 |
| Moons test accuracy | Logistic Regression 0.897; MLP A–D 0.893 / 0.987 / 0.983 / 0.980 |
| Circles test accuracy | Logistic Regression 0.473; MLP A–D 0.960 / 0.987 / 0.983 / 0.987 |
| Digits test accuracy | Logistic Regression 0.967; MLP 0.978 (macro-F1 0.966 vs. 0.978) |
| Capacity study (digits) | test accuracy A 0.950, B 0.972, C 0.978, D 0.975 – no gain beyond C |
| Regularisation on D | test acc none 0.975, dropout 0.983, L2 0.978, early stopping 0.975; L2 halves the validation loss |

## Implementation notes

- Models are Keras `Sequential` stacks of `Dense` layers that output logits; losses use `from_logits=True` (`BinaryCrossentropy` for the binary problems, `SparseCategoricalCrossentropy` for digits). Optimiser: Adam.
- The tiny full-batch XOR / Moons / Circles problems use a custom `tf.function` training step (thousands of full-batch epochs); the digits experiments use `model.compile` / `model.fit` with a callback that records train/validation loss and accuracy per epoch in inference mode and implements early stopping.
- L2 regularisation: `kernel_regularizer=l2(1e-3)` on every `Dense` layer; dropout rate 0.3 after each hidden layer.

## Reproducibility

- Global seed `42` via `keras.utils.set_random_seed` (Python, NumPy, TensorFlow), op determinism enabled, single CPU thread, oneDNN disabled, default Keras initialisation (Glorot-uniform).
- Splits: Moons/Circles stratified 70/30; Digits stratified 80/20 train–test, then 15 % of train as validation. Scalers are fitted on the training part only.
- Hyper-parameters (learning rate, batch size, epochs, activations) are listed in the settings table in Section 2 of the notebook.
- To re-run: `pip install tensorflow scikit-learn pandas matplotlib jupyter`, open `Lab_04.ipynb` and run all cells (about 2–3 minutes on CPU). Results are written to `results/`. Exact numbers can differ slightly on other TensorFlow versions or hardware.

## Files in `results/`

`xor_boundary.png`, `xor_loss_curves.png`, `moons_circles_data.png`, `moons_boundary.png`, `circles_boundary.png`, `moons_circles_accuracy.png`,
`digits_samples.png`, `digits_class_distribution.png`, `digits_mlp_curves.png`, `confusion_matrix.png`, `digits_correct.png`, `digits_misclassified.png`,
`capacity_curves.png`, `capacity_vs_accuracy.png`, `regularisation_curves.png`, `experiment_results.csv`, `regularisation_results.csv`, `summary_all_experiments.csv`

## AI-assistance disclosure

An AI assistant (Claude, Anthropic) was used to draft the notebook code and the written analysis. I executed the notebook, checked the outputs and
am responsible for understanding and explaining every part of the submission.
