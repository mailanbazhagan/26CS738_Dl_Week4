# Lab 04 -- Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Course:** 26CS738 -- Deep Learning\
**Register Number:** CB.SC.P2CSE26024\
**Laboratory:** Lab 04\
**Framework:** PyTorch\
**Programming Language:** Python\
**Platform:** Google Colab

## 1. Problem Statement

A single-layer Perceptron can learn only linear decision boundaries and
cannot solve nonlinear classification problems such as XOR. This
laboratory explores how Multi-Layer Perceptrons (MLPs) use hidden layers
and nonlinear activation functions to learn complex patterns. It also
investigates handwritten digit recognition, model capacity, overfitting
and generalisation.

## 2. Objectives

-   Understand the limitations of a single-layer Perceptron.
-   Implement and train MLP models using PyTorch.
-   Understand hidden layers and nonlinear activation functions.
-   Visualise nonlinear decision boundaries.
-   Apply MLPs to multiclass classification.
-   Compare network width, depth and model capacity.
-   Analyse performance, generalisation and overfitting.

## 3. Technologies and Tools

  Technology     Purpose
  -------------- -------------------------------------
  Python         Programming language
  PyTorch        Neural network implementation
  NumPy          Numerical operations
  Pandas         Data handling
  Matplotlib     Visualisation
  Seaborn        Statistical visualisation
  Scikit-learn   Datasets, preprocessing and metrics
  Google Colab   Development environment

## 4. Experimental Setup

-   Framework: PyTorch
-   Random seed: 42
-   Device: CPU
-   Optimiser: Adam
-   Activation functions: ReLU and Tanh
-   Loss functions: BCEWithLogitsLoss and CrossEntropyLoss

Learning rates, epochs, preprocessing methods, architectures and data
splits are documented in the notebook for each experiment.

## 5. Laboratory Exercises

### Exercise 1 -- Can an MLP Solve What a Perceptron Cannot? (XOR)

**Objective:** Investigate the limitation of a single-layer Perceptron
and understand how an MLP learns nonlinear relationships.

**Tasks performed:** 1. Implemented a single-layer model with two inputs
and one output. 2. Trained the model using the XOR dataset. 3.
Implemented an MLP with one hidden layer and nonlinear activation. 4.
Experimented with 2, 4 and 8 hidden neurons. 5. Compared predictions and
classification performance. 6. Visualised decision boundaries. 7.
Analysed why additional epochs or learning-rate changes cannot overcome
a linear decision boundary.

**Observation:** A single-layer Perceptron cannot correctly learn XOR
because the data is not linearly separable. An MLP can learn the
relationship using hidden layers and nonlinear activation functions.

### Exercise 2 -- Discovering Nonlinear Decision Boundaries

**Objective:** Investigate how MLPs learn nonlinear decision boundaries
using synthetic datasets.

**Datasets:** Two Moons and Circles\
**Baseline:** Logistic Regression

  Model   Architecture
  ------- -----------------
  MLP A   2 → 4 → 1
  MLP B   2 → 8 → 1
  MLP C   2 → 8 → 8 → 1
  MLP D   2 → 32 → 32 → 1

**Tasks performed:** 1. Generated and visualised both datasets. 2.
Created training and testing splits. 3. Trained Logistic Regression as a
baseline. 4. Trained four MLP architectures using nonlinear activation
functions. 5. Visualised learned decision boundaries. 6. Compared
training and testing accuracy. 7. Analysed the effects of network width
and depth.

**Observation:** MLPs can learn complex nonlinear decision boundaries.
Increasing network width or depth does not always improve testing
performance and may lead to overfitting.

### Exercise 3 -- MLP for Handwritten Digit Recognition

**Objective:** Apply an MLP to classify handwritten digits from 0 to 9.

**Dataset:** Scikit-learn Digits Dataset. It contains 1,797 grayscale
images of size 8 × 8 pixels, represented by 64 features.

**Suggested MLP architecture:**

  Layer            Configuration
  ---------------- -------------------
  Input            64 features
  Hidden Layer 1   128 neurons, ReLU
  Hidden Layer 2   64 neurons, ReLU
  Output           10 neurons

**Tasks performed:** 1. Loaded and explored the dataset. 2. Visualised
representative handwritten digits. 3. Flattened images into
64-dimensional feature vectors. 4. Applied feature scaling. 5. Created a
stratified training and testing split. 6. Trained Logistic Regression as
a baseline. 7. Implemented and trained an MLP. 8. Evaluated
classification performance. 9. Generated a confusion matrix. 10.
Visualised correctly and incorrectly classified examples. 11. Compared
Logistic Regression and MLP performance.

**Evaluation metrics:** Accuracy, macro precision, macro recall, macro
F1-score and confusion matrix.

**Observation:** MLPs can learn useful patterns for handwritten digit
recognition. However, visually similar digits may be misclassified, and
flattening images removes spatial relationships.

### Exercise 4 -- Understanding Model Capacity, Overfitting and Generalisation

**Objective:** Investigate how network size and depth influence model
performance and generalisation.

  Experiment   Hidden-layer configuration
  ------------ ----------------------------------
  A            1 layer -- 8 neurons
  B            1 layer -- 64 neurons
  C            2 layers -- 128, 64 neurons
  D            3 layers -- 256, 128, 64 neurons

**Tasks performed:** 1. Compared different MLP architectures. 2.
Calculated trainable parameters. 3. Evaluated training, validation and
testing performance. 4. Recorded training and validation loss. 5.
Measured training time. 6. Compared model capacity and generalisation.
7. Investigated dropout and regularisation.

**Observation:** Increasing model capacity does not always improve
testing performance. Dropout and weight decay can help reduce
overfitting and improve generalisation.

## 6. Overall Analysis and Findings

**1. What can an MLP learn that a single-layer Perceptron cannot?**

An MLP can learn complex nonlinear patterns, such as XOR, while a
single-layer Perceptron can learn only linear decision boundaries.

**2. What did you observe about the role of hidden layers and nonlinear
activation functions?**

Hidden layers help learn complex features, while nonlinear activation
functions allow the network to identify nonlinear relationships.

**3. Did increasing network depth or width consistently improve
performance?**

No. Increasing depth or width did not always improve testing accuracy
and could lead to overfitting.

**4. What did the real-world classification experiment teach you about
the capabilities and limitations of an MLP?**

The handwritten digit experiment showed that MLPs can classify complex
data effectively, but may struggle with visually similar digits and lose
spatial information when images are flattened.

**5. What would you investigate next to improve the model?**

I would investigate CNNs, dropout, regularisation, hyperparameter tuning
and data augmentation to improve accuracy and generalisation.

## 7. Results and Visualisations

The notebook generates experimental results and visualisations,
including: - XOR dataset and decision boundaries. - Two Moons and
Circles datasets. - Nonlinear MLP decision boundaries. - Training and
testing accuracy comparisons. - Handwritten digit samples. - Confusion
matrix. - Correctly and incorrectly classified digit examples. - Model
architecture comparison. - Training and validation loss curves.

Actual performance metrics are generated by executing the notebook.

## 8. How to Run the Notebook

1.  Clone or download this repository.
2.  Open the `.ipynb` notebook using Google Colab.
3.  Select a Python runtime.
4.  Execute all cells sequentially.
5.  Review the generated metrics, plots and observations.

## 9. Conclusion

This laboratory demonstrates how Multi-Layer Perceptrons overcome the
limitations of single-layer Perceptrons by learning nonlinear
relationships. Through XOR classification, synthetic datasets and
handwritten digit recognition, the experiments provide an understanding
of neural network architectures, classification performance, model
capacity, overfitting and generalisation.


## 10. AI Assistance Disclosure

ChatGPT was used for debugging, concept clarification.
