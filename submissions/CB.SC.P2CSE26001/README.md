## Week 4 Laboratory Submission

**Student Name:** Aakaash Pavangat  
**Roll Number:** CB.SC.P2CSE26001  
**Laboratory:** Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

### Submission Checklist

- [x] My notebook is located in `submissions/CB.SC.P2CSE26001/`.
- [x] The notebook is named `Lab_04.ipynb`.
- [x] I have included my student-level `README.md`.
- [x] I have implemented the XOR experiment using a single-layer model and MLPs.
- [x] I have compared Logistic Regression and MLPs on the Two Moons and Circles datasets.
- [x] I have included nonlinear decision-boundary visualisations.
- [x] I have applied an MLP to handwritten digit recognition.
- [x] I have evaluated the models using classification metrics and a confusion matrix.
- [x] I have investigated model capacity, overfitting and generalisation.
- [x] I have included a dropout and weight-decay experiment.
- [x] Relevant notebook cells have been executed successfully.
- [x] My pull request contains only my own submission files.

### Summary of Work

Implemented Multi-Layer Perceptrons using TensorFlow/Keras to explore nonlinear classification. Experiments include XOR, Two Moons and Circles datasets, handwritten digit recognition, and the effects of model capacity and regularisation.

### Framework and Implementation

TensorFlow/Keras was used to build and train the MLP models. Scikit-learn was used for dataset generation, preprocessing, Logistic Regression baselines and evaluation metrics. Binary classification used sigmoid activation with binary cross-entropy, while multiclass classification used softmax with sparse categorical cross-entropy.

### XOR Investigation

Compared a single-layer linear model with MLPs containing 2, 4 and 8 hidden neurons. The experiment demonstrates why a linear decision boundary cannot separate XOR and how a nonlinear hidden layer can learn the relationship.

### Nonlinear Decision Boundaries

Compared Logistic Regression with four MLP architectures on the Two Moons and Circles datasets. Decision-boundary plots and accuracy results were used to study the effect of network width and depth.

### Handwritten Digit Recognition

Used the Scikit-learn Digits dataset of 8×8 grayscale images across ten classes. Compared Logistic Regression and an MLP using accuracy, macro precision, recall, F1-score, a confusion matrix, and examples of correct and incorrect predictions.

### Model Capacity and Generalisation

Compared four MLP architectures using training, validation and test performance, loss curves, parameter counts and training time. An additional experiment examined dropout and weight decay.

### Responsible Use of AI Coding Assistants

ChatGPT was used for debugging assistance and understanding concepts. I reviewed the implementation and results and am responsible for explaining the submitted work.

### Declaration

I confirm that this is my individual submission, that I have reviewed and executed the notebook, and that I can explain the mathematical reasoning, implementation, experimental setup and results during evaluation.
