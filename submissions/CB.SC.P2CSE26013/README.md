# Lab 04 – Multi-Layer Perceptron (MLP)

## Student Details
- **Name:** Bhavana
- **Roll Number:** CB.SC.P2CSE26013
- **Course:** Deep Learning
- **Lab:** 04 – Multi-Layer Perceptron

## Objective
The objective of this laboratory is to understand how Multi-Layer Perceptrons learn nonlinear relationships using hidden layers and nonlinear activation functions.

## Framework and Tools
- Python
- TensorFlow/Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab

## Exercises Completed

### Exercise 1 – XOR Classification
- Implemented a single-layer Perceptron.
- Implemented an MLP with hidden-layer sizes of 2, 4 and 8 neurons.
- Compared predictions and classification accuracy.
- Visualised decision boundaries.
- Studied why an MLP can solve nonlinear XOR problems.

### Exercise 2 – Nonlinear Classification
- Generated Two Moons and Circles datasets.
- Compared Logistic Regression with four MLP architectures.
- Studied the effects of network width and depth.
- Visualised nonlinear decision boundaries.
- Compared training and testing performance.

### Exercise 3 – Handwritten Digit Recognition
- Used the Scikit-learn Digits dataset.
- Applied feature normalisation.
- Trained Logistic Regression and an MLP.
- Evaluated accuracy, precision, recall and F1-score.
- Generated a confusion matrix.
- Visualised correctly and incorrectly classified digits.

### Exercise 4 – Model Capacity
- Implemented four MLP architectures with different hidden-layer configurations.
- Compared trainable parameters, training accuracy, test accuracy and losses.
- Visualised validation accuracy and validation loss.
- Analysed model capacity, overfitting and generalisation.

## Results Summary

| Experiment | Result |
|---|---|
| XOR – Single-layer Perceptron | 50% accuracy |
| XOR – MLP with 4 neurons | 100% accuracy |
| Two Moons – Best MLP | 99% test accuracy |
| Circles – MLP | 98.5% test accuracy |
| Digits – Logistic Regression | 95.56% accuracy |
| Digits – MLP | 97.5% accuracy |
| Model Capacity – Best Model | 98.61% test accuracy |

## Folder Structure

```text
submissions/
└── YOUR_ROLL_NUMBER/
    ├── README.md
    ├── Lab_04.ipynb
    └── results/
        ├── xor_decision_boundary.png
        ├── moons_decision_boundary.png
        ├── circles_decision_boundary.png
        ├── confusion_matrix.png
        └── model_comparison.png
```

*Save the actual plots generated in your notebook in the results folder. Update filenames if your saved plots use different names.*

## Learning Outcomes
- Understood the limitations of a single-layer Perceptron.
- Learned how hidden layers and nonlinear activations work.
- Implemented MLP models using TensorFlow/Keras.
- Understood nonlinear decision boundaries.
- Applied neural networks to handwritten digit classification.
- Studied model capacity, overfitting and generalisation.

## References
- TensorFlow: https://www.tensorflow.org/
- Scikit-learn: https://scikit-learn.org/
- NumPy: https://numpy.org/
- Matplotlib: https://matplotlib.org/

## AI Assistance Disclosure
AI assistance was used to understand concepts, troubleshoot errors and improve explanations. All experiments were executed in Google Colab.