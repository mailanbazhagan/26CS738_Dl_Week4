# Lab 04 - Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Student Name:** Amrish Seenu R  
**Roll Number:** CB.SC.P2CSE26002  
**Course:** 26CS738 - Deep Learning

## About the experiment

The aim of this laboratory is to understand how a Multi-Layer Perceptron (MLP) learns nonlinear relationships and how its performance changes with network architecture and activation functions. The experiments start with XOR, move to synthetic datasets, and then use handwritten digit images for multiclass classification.

## Implementation

- **Phase I - XOR:** A classical Perceptron, a single-layer BCE model and five MLP architectures (2→2→1, 2→4→1, 3→4→1, 2→8→1 and 2→8→64→1) were investigated. Identity and Tanh activations were compared using three random seeds. Predictions, confusion matrices and decision boundaries were generated.
- **Phase II - Synthetic data:** Two Moons and Circles datasets generated using Scikit-learn were classified using Logistic Regression and four MLP architectures. Training and testing performance and decision boundaries were compared.
- **Phase III - Handwritten digits:** The Scikit-learn Digits dataset and the actual MNIST dataset were used. MNIST was evaluated at both its original 28×28 resolution and a resized 8×8 resolution. The classroom architecture was 64→128→256→10 with ReLU hidden layers and Softmax probabilities at inference.
- **Capacity and regularisation:** Multiple MLP widths and depths were tested on the same Digits split. Dropout (0.30) was investigated to understand its effect on training, validation and test performance.

## Main results

| Experiment | Model | Accuracy |
|---|---|---:|
| XOR | Classical Perceptron (seed 42) | 50.00% |
| XOR | 2→4→1 Tanh MLP (seed 42) | 100.00% |
| Two Moons | Logistic Regression | 88.00% |
| Two Moons | MLP C | 99.33% |
| Circles | Logistic Regression | 45.33% |
| Circles | MLP D | 100.00% |
| Scikit-learn Digits | Logistic Regression | 95.56% |
| Scikit-learn Digits | 64→128→64→10 MLP | 96.39% |
| Scikit-learn Digits | 64→128→256→10 MLP | 95.83% |
| Scikit-learn Digits | Model D with dropout | 97.78% |
| MNIST 28×28 | Linear softmax | 92.39% |
| MNIST 28×28 | 784→128→256→10 MLP | 97.73% |
| MNIST 8×8 | Linear softmax | 86.67% |
| MNIST 8×8 | 64→128→256→10 MLP | 96.53% |

XOR accuracy refers to the four truth-table inputs used for training. The other accuracies refer to held-out test data.

## Key observations

- The classical Perceptron could not correctly classify all four XOR inputs, even after 1,500 epochs.
- Increasing the number of hidden layers without nonlinear activation did not solve XOR. The Tanh models with four or more hidden neurons solved it in all three tested initialisations.
- The MLPs learned curved decision boundaries on Moons and Circles, whereas Logistic Regression produced a straight-line boundary.
- An MLP can recognise handwritten digits well, but some digits with similar shapes remain difficult to classify.
- Resizing MNIST to 8×8 reduced the MLP parameter count from 136,074 to 43,914. Test accuracy decreased from 97.73% to 96.53%.
- Increasing network size did not always improve test performance. On Digits, the 128-64 MLP performed slightly better than the 128-256 MLP.
- Dropout improved the observed test accuracy of model D from 96.94% to 97.78% and reduced validation loss, although validation accuracy decreased slightly.

## Conclusion

The experiments show that nonlinear activation functions help an MLP learn patterns that a single-layer Perceptron cannot represent. Hidden layers provide flexibility, but model size alone does not guarantee better generalisation. Training and validation curves, test metrics, confusion matrices and incorrect predictions are useful for understanding the strengths and limitations of a model.

## Reproducibility and running the notebook

Open `Lab_04.ipynb` in Jupyter Notebook or VS Code and run all cells in order.

The recorded environment uses Python 3.11.9, PyTorch 2.4.1+cu118, Scikit-learn 1.6.1, NumPy 2.0.2 and pandas 2.2.3. Matplotlib and torchvision 0.19.1+cpu are also required. The main random seed is 42. XOR uses seeds 42, 7 and 21. Small experiments ran on CPU; MNIST ran on CUDA. The first MNIST run requires internet access to download the dataset. The notebook documents hyperparameters, normalisation and data splits.

The `results/` folder contains the saved plots, comparison tables, confusion matrices, predictions and training histories. A generated results ZIP is only a convenience for transferring results and is not required in the GitHub submission.

## AI assistance

ChatGPT assisted with Python implementation, debugging, experimental setup, mathematical explanations and drafting the written interpretations from the executed numerical results. The notebook was executed by the student, and the results and visualisations are included.
