# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

## Student Details
- **Student Name:** Kusuma Venkata Pavan Kumar Reddy Mollala
- **Roll Number:** CB.SC.P2CSE26019

## Course Details
- **Course Code:** 26CS738 – Deep Learning
- **Programme:** M.Tech. Computer Science and Engineering
- **Semester:** II
- **Academic Year:** 2026–2027
- **Institution:** Amrita Vishwa Vidyapeetham
- **School:** Amrita School of Computing, Coimbatore

## Laboratory Information
- **Lab:** 04
- **Topic:** Beyond the Perceptron – Exploring the Power of Multi-Layer Perceptrons
- **Framework:** TensorFlow / Keras
- **Submission:** Individual GitHub Fork-and-Pull-Request

---

## 1. Aim

To investigate how hidden layers and nonlinear activation functions allow Multi-Layer Perceptrons (MLPs) to learn nonlinear relationships, and to evaluate their performance on synthetic binary classification and handwritten-digit recognition tasks.

## 2. Exercises

1. **XOR classification:** Compare a single-layer linear model with MLPs having 2, 4, and 8 hidden neurons.
2. **Nonlinear decision boundaries:** Compare Logistic Regression and MLP architectures on `make_moons()` and `make_circles()`.
3. **Handwritten digit recognition:** Compare Logistic Regression with a TensorFlow/Keras MLP on Scikit-learn's 8×8 digits dataset.
4. **Model capacity and generalisation:** Compare four MLP architectures and investigate L2 regularisation.

## 3. Framework and Setup

- TensorFlow/Keras is used to implement and train neural networks.
- Scikit-learn is used for datasets, data splitting, feature scaling, Logistic Regression, and evaluation metrics.
- NumPy, Pandas, and Matplotlib are used for data processing, result tables, and visualisation.
- Random seed: `42`.
- Binary classification loss: `BinaryCrossentropy(from_logits=True)`.
- Multiclass classification loss: `SparseCategoricalCrossentropy(from_logits=True)`.
- Optimiser: Adam.
- Digit pixel scaling: divide pixel values by 16 to map them to the range [0, 1].
- Stratified train/validation/test partitions are used for the digit experiment.

Install the required packages from a terminal or notebook cell:

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

Run `Lab_04.ipynb` from top to bottom. The notebook prints framework versions and records model architectures, trainable parameter counts, hyperparameters, evaluation metrics, and training times.

## 4. Experiment Configurations

### Exercise 1 – XOR

- Dataset: the four possible binary input pairs.
- Baseline: one linear output unit.
- MLPs: one hidden layer with 2, 4, or 8 ReLU neurons.
- Purpose: demonstrate why a single linear decision boundary cannot classify XOR correctly.

### Exercise 2 – Nonlinear decision boundaries

Datasets:
- `make_moons()`
- `make_circles()`

Models:
- Logistic Regression baseline
- MLP: 2 → 4 → 1
- MLP: 2 → 8 → 1
- MLP: 2 → 8 → 8 → 1
- MLP: 2 → 32 → 32 → 1

A stratified 75%/25% train/test split is used. `StandardScaler` is fitted only on the training data and then applied to both partitions.

### Exercise 3 – Handwritten digit recognition

The Scikit-learn `load_digits()` dataset contains 1,797 grayscale images. Each image is 8×8 pixels and is represented by 64 input features. There are ten digit classes.

- Baseline: Logistic Regression.
- MLP: 64 → 128 → 64 → 10.
- Pixel values are divided by 16.
- The output layer produces ten logits.
- Evaluation: accuracy, macro precision, macro recall, macro F1-score, confusion matrix, and examples of correct and incorrect predictions.

### Exercise 4 – Capacity and generalisation

The following architectures are compared:

| Model | Architecture |
|---|---|
| A | 64 → 8 → 10 |
| B | 64 → 64 → 10 |
| C | 64 → 128 → 64 → 10 |
| D | 64 → 256 → 128 → 64 → 10 |

The experiment records trainable parameters, training time, and train/validation/test performance. L2 regularisation is also tested on architecture C with a penalty value of `0.001`.

---

# 5. Observation Questions and Answers

## 5.1 Exercise 1 – XOR: observations and answers

### 1. Why is XOR not linearly separable?

The XOR points with target 0 are (0, 0) and (1, 1), while the points with target 1 are (0, 1) and (1, 0). These two classes occupy opposite corners of a square. No single straight line can place both target-0 points on one side and both target-1 points on the other side. Therefore, XOR is not linearly separable in its original two-dimensional input space.

### 2. What role does the hidden layer play?

The hidden layer learns intermediate representations of the input. Each hidden neuron responds to a different combination of the input features. The output layer combines these learned features to classify the XOR patterns. This allows the network to form a nonlinear decision boundary rather than being restricted to one straight line.

### 3. Why is a nonlinear activation function important?

Without a nonlinear activation function, a sequence of dense layers is mathematically equivalent to a single linear transformation. ReLU introduces nonlinearity, allowing the MLP to represent more complex relationships and separate XOR classes.

### 4. Does increasing the number of hidden neurons always improve the result?

No. More neurons increase the model's representational capacity, but they do not guarantee better predictions. A small network may already be sufficient for XOR. Larger networks can take longer to train and may learn different solutions depending on initial weights and optimisation. The predictions and accuracy table for widths 2, 4, and 8 should be used to judge this experiment.

### 5. Can different initialisations lead to different learned parameters or outcomes?

Yes. Neural-network weights are usually initialised with different starting values. Training begins from those values, so different initialisations can lead to different optimisation paths and final parameters. For a small problem such as XOR, a particular initialisation may converge faster or more reliably than another. Fixing the random seed makes the experiment more reproducible.

### 6. Why can increasing epochs or changing the learning rate not remove the linear model's limitation?

Epochs and learning rate affect how the parameters are optimised; they do not change the model's structure. A single-layer model still produces a linear decision boundary regardless of how long it is trained. Since XOR requires a nonlinear boundary, the model needs a suitable nonlinear architecture, not merely more optimisation.

## 5.2 Exercise 2 – Nonlinear decision boundaries: observations and answers

### 1. Why does Logistic Regression struggle with `make_moons()` and `make_circles()`?

Logistic Regression creates a linear decision boundary. The two classes in the moons and circles datasets have curved, nonlinear structures. A straight line cannot accurately separate these shapes, so Logistic Regression may underfit the data.

### 2. How do MLPs learn nonlinear decision boundaries?

An MLP applies trainable transformations in its hidden layers and uses nonlinear activation functions such as ReLU. These operations allow it to combine input features into more complex representations and approximate curved decision boundaries.

### 3. What is the effect of increasing the number of hidden neurons?

Increasing the number of hidden neurons increases the width and representational capacity of the network. A wider network can learn more complex patterns, but it may also require more training time and can overfit. More neurons do not guarantee better test performance.

### 4. Does adding more hidden layers always improve performance?

No. Additional hidden layers increase network depth and can help learn more complex feature representations. However, deeper networks are not automatically better. Their performance depends on the dataset, architecture, optimisation, and amount of training data. Training and test metrics should be compared to determine whether added depth is useful.

### 5. How can overfitting be identified in these experiments?

Overfitting is suggested when a model achieves very high training performance but noticeably lower test performance. A complex decision boundary that follows individual training points too closely can also indicate overfitting. A large difference between training and test scores is a useful warning sign.

### 6. How do training and testing results differ?

Training performance measures how well the model fits observations used to update its weights. Testing performance measures how well it predicts unseen observations. Similar, strong training and testing scores suggest better generalisation. Much higher training performance than testing performance suggests overfitting, while low scores on both sets suggest underfitting. The generated tables should be used to identify which pattern occurred for each dataset and architecture.

## 5.3 Exercise 3 – Handwritten digit recognition: observations and answers

### 1. Which digit classes are most frequently confused?

The confusion matrix shows this directly: inspect its off-diagonal cells and identify the largest values. These cells represent true digits that the model predicted as another digit. Digit pairs with similar shapes or stroke patterns are often harder to distinguish, but the exact pairs must be taken from the confusion matrix produced by this run.

### 2. Does the MLP outperform Logistic Regression on this dataset?

The answer should be determined from the test-set comparison table. Compare accuracy and macro-averaged precision, recall, and F1-score for both models. The MLP can learn nonlinear combinations of pixel features and may therefore outperform the linear Logistic Regression baseline. However, the result is empirical: report the values from the executed notebook rather than assuming the MLP wins every metric.

### 3. What do the misclassified examples reveal about the task?

The displayed examples show that some handwritten digits are ambiguous, unusually shaped, faint, or similar to another class. A model may focus on the dominant strokes but fail when a digit is written in an uncommon style. Reviewing these examples helps explain errors that cannot be understood from accuracy alone.

### 4. What information may be lost when an image is flattened?

Flattening an 8×8 image into 64 features preserves the pixel values but removes the explicit two-dimensional arrangement from the input structure. The MLP receives a vector and does not inherently know which pixels are neighbours or form a local edge. It must learn useful relationships from the feature positions.

### 5. Why might a CNN be more suitable for image data?

A Convolutional Neural Network uses filters that detect local patterns such as edges, curves, and strokes. Convolutional filters share their weights across image locations and preserve spatial relationships in intermediate feature maps. This makes CNNs well suited to image tasks, where nearby pixels and local shapes are important.

## 5.4 Exercise 4 – Model capacity, overfitting and generalisation: observations and answers

### 1. Does increasing model capacity always improve test performance?

No. Increasing width or depth gives the model more trainable parameters and the ability to represent more complex functions. However, the additional capacity may not be useful for the available data. A larger model can fit the training set more closely without improving performance on unseen examples. The capacity comparison table should be used to identify the best test result in this experiment.

### 2. How can overfitting be identified from training and validation curves?

Overfitting is suggested when training loss continues to decrease while validation loss stops decreasing and begins to rise. A growing gap between training accuracy and validation accuracy is another warning sign. If both losses remain high, the model may instead be underfitting. Early stopping monitors validation loss and restores the weights from the best validation epoch.

### 3. What is the difference between model capacity and generalisation?

Model capacity is the complexity of the functions that a model can represent. Generalisation is the ability of the trained model to make accurate predictions on data that was not used for training. High capacity can help learn complex patterns, but it does not automatically produce good generalisation.

### 4. Which regularisation strategy was investigated, and what was observed?

L2 regularisation was investigated by adding a penalty to large weights in the C architecture. Compare the model with L2 regularisation against the same architecture without L2 using the train, validation, and test accuracy table. If the regularised model has a smaller training–validation gap or better validation/test performance, this suggests a benefit in this run. If its performance is lower, the penalty may be too strong or may not suit this split. The conclusion must follow the measured results.

---

# 6. Final Reflection – Answered

### 1. What can an MLP learn that a single-layer Perceptron cannot?

An MLP can learn nonlinear relationships and decision boundaries because it combines multiple trainable layers with nonlinear activation functions. A single-layer Perceptron is limited to a linear boundary in the input feature space. For example, an MLP can learn the XOR pattern, whereas a single linear Perceptron cannot correctly separate its two classes.

### 2. What did you observe about the role of hidden layers and nonlinear activation functions?

Hidden layers learn intermediate feature representations from the inputs. Nonlinear activation functions allow the network to combine these representations in ways that are not equivalent to one linear transformation. Without nonlinear activations, stacking dense layers would still produce only a linear mapping. Both hidden layers and nonlinear activations are therefore important for learning nonlinear patterns.

### 3. Did increasing network depth or width consistently improve performance?

No. Increasing width or depth increases the number of trainable parameters and the model's capacity, but it does not guarantee better validation or test performance. A larger network may fit the training data more closely, take longer to train, or overfit. The best configuration should be selected using the validation and test results from the experiment, not by choosing the largest architecture.

### 4. What did the handwritten-digit experiment teach you about the capabilities and limitations of an MLP?

The handwritten-digit experiment shows that an MLP can learn useful nonlinear combinations of pixel values and classify examples into multiple classes. It also shows that errors remain, especially for visually similar or unusually written digits. Flattening each image into a vector removes explicit spatial neighbourhood information, which is one reason a CNN can be a stronger choice for image recognition.

### 5. What would you investigate next to improve the model?

I would investigate CNN architectures that preserve the two-dimensional structure of digit images, tune learning rate and batch size systematically, compare different activation functions, and test dropout or other regularisation methods. I would also inspect class-wise errors and use data augmentation where appropriate. Any improvement would be evaluated on a held-out test set to check that it generalises.

---

## 7. Overall Observations and Conclusion

The experiments demonstrate the central advantage of an MLP over a single-layer Perceptron: hidden layers with nonlinear activation functions allow the model to learn nonlinear decision boundaries. The XOR task illustrates the limitation of a single linear boundary in a direct and small example. The moons and circles experiments extend this idea to curved class structures and show why a linear baseline can underfit nonlinear data.

The handwritten-digit experiment demonstrates that an MLP can be applied to a practical multiclass task using a vector of pixel features. Accuracy alone is not enough to assess this model; macro-averaged metrics, the confusion matrix, and examples of incorrect predictions provide additional information about class-wise performance and error patterns.

The capacity experiments show why the largest network should not automatically be selected. Parameter count, training and validation curves, test performance, and training time should all be considered. A model that fits the training data very well may still generalise poorly. Early stopping and L2 regularisation are useful techniques to investigate when the curves indicate overfitting.

**Final conclusion:** Hidden layers increase the representational power of a neural network, while nonlinear activation functions make it possible to learn relationships that cannot be represented by a single linear decision boundary. Good model selection still requires careful comparison on held-out data and an understanding of the trade-off between model capacity and generalisation.

## 8. Results Folder

The notebook generates plots and CSV files in the `results/` directory, including:
- XOR predictions and decision-boundary visualisations.
- Moons and circles decision-boundary plots.
- Digit samples and prediction examples.
- Training curves and confusion matrix.
- Capacity and regularisation comparison tables.

**Important:** Execute the notebook from top to bottom to generate the results. The exact best-performing architecture, confused digit pairs, and numerical metrics depend on the actual run; use the values printed by your notebook when reporting experimental findings. This README intentionally does not invent metric values.

## 9. AI-Assistance Disclosure

AI assistance was used to help organise the notebook, explain concepts, and draft portions of the implementation. The student is responsible for verifying and understanding the submitted work and explaining it during individual evaluation.
