# Lab 04 – Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Student:** Karthika S  
**University roll number:** CB.SC.P2CSE26011  
**Programme:** M.Tech CSE  
**Course:** 26CS738 – Deep Learning

## Aim

Investigate the relationship between network architecture, nonlinear decision boundaries, and generalisation through XOR, synthetic classification and MNIST handwritten-digit recognition.

## Experimental workflow

| Exercise | Dataset | Method |
|---|---|---|
| 1 | XOR | Single sigmoid classifier and 2/4/8-unit tanh MLPs; three seeds |
| 2 | Two Moons and Circles | Logistic Regression and four tanh MLP architectures |
| 3 | MNIST | Multinomial Logistic Regression and dense ReLU MLP |
| 4 | MNIST | Four network capacities and an L2-regularised variant of D |

The main framework is TensorFlow/Keras, using the high-level `compile()` and `fit()` API with seeded tf.data batches. Results were generated on CPU with Python 3.12.16, TensorFlow 2.20.0, Keras 3.16.0, NumPy 2.5.5, pandas 2.2.3 and scikit-learn 1.8.0.

## Dataset and training setup

- **XOR:** four truth-table inputs, trained on all four points (no test split). Adam 0.04, batch size 4, 400 epochs, binary cross-entropy; seed 11, 29, 53. Two additional single-layer learning-rate/epoch settings check the representational limitation.
- **Synthetic data:** 800 examples per dataset; Moons noise 0.18, Circles noise 0.12 and factor 0.4; stratified 70:30 train/test split (560/240). StandardScaler is fitted only on training data. MLPs use tanh, sigmoid, Adam 0.015, binary cross-entropy, 100 epochs and batch size 64.
- **MNIST:** 70,000 images of shape 28×28. The original partitions are combined and stratified into 49,000 training, 10,500 validation and 10,500 test examples (70/15/15, seed 11), then flattened to 784 input features and divided by 255. This is not the standard benchmark split.
- The reference MLP is 784–128–64–10, using ReLU, softmax, RMSprop (0.001), sparse categorical cross-entropy, batch size 512 and 10 epochs. Logistic Regression uses LBFGS, C=1, tolerance 0.001 and max 150 iterations.
- Capacity models use the same data and fitting settings. D-L2 adds a hidden-kernel L2 penalty of 0.0001, while D does not; the parameter count is unchanged. Final loss values are data cross-entropy, and plot histories show each model's actual objective. Time measurements depend on hardware.
- The same fitted models used for metrics are used to draw decision boundaries. The test partition is used for final descriptive comparisons, not for tuning.

**Dataset substitution:** The original handout specifies scikit-learn Digits (8×8). This implementation uses the full MNIST (28×28) dataset as requested. Confirm that the instructor permits the substitution before submission.

## Executed results

### XOR (all four training points)

| Model | Seed 11 | Seed 29 | Seed 53 | Parameters |
|---|---|---|---|---|
| Single sigmoid | 75.00% | 50.00% | 75.00% | 3 |
| MLP-2 | 100.00% | 100.00% | 100.00% | 9 |
| MLP-4 | 100.00% | 100.00% | 100.00% | 17 |
| MLP-8 | 100.00% | 100.00% | 100.00% | 33 |

### Synthetic classification

| Model | Moons test accuracy | Circles test accuracy |
|---|---|---|
| Logistic Regression | 89.17% | 50.00% |
| MLP A | 89.58% | 98.33% |
| MLP B | 97.08% | 99.58% |
| MLP C | 97.92% | 100.00% |
| MLP D | 97.50% | 99.58% |

The highest observed Moons accuracy was 97.92% (MLP C); for Circles it was 100.00% (MLP C). The linear baseline cannot describe curved or enclosed class regions.

### MNIST digit recognition

| Model | Parameters | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| Logistic Regression | 7,850 | 92.00% | 91.93% | 91.87% | 91.89% |
| MLP 128-64 | 109,386 | 96.99% | 97.00% | 96.97% | 96.98% |

The MLP's improvement over Logistic Regression was +4.99 percentage points on 10,500 held-out images. Confusion matrices, per-class reports and example predictions are saved in results/.

### Capacity and L2 experiment

| Model | Parameters | Train accuracy | Validation accuracy | Test accuracy | Train data loss | Validation data loss | Fit time (s) |
|---|---|---|---|---|---|---|---|
| A | 6,370 | 90.90% | 90.33% | 90.03% | 0.3208 | 0.3335 | 3.11 |
| B | 50,890 | 96.87% | 95.92% | 95.61% | 0.1108 | 0.1410 | 3.69 |
| C | 109,386 | 98.70% | 97.20% | 96.99% | 0.0445 | 0.0927 | 7.73 |
| D | 242,762 | 99.52% | 97.90% | 97.64% | 0.0162 | 0.0787 | 6.65 |
| D-L2 | 242,762 | 99.47% | 98.01% | 97.77% | 0.0193 | 0.0748 | 6.76 |

The highest observed test accuracy was 97.77% (D-L2); the highest final validation accuracy was 98.01% (D-L2). L2 changed D's test accuracy by +0.13 pp, validation data loss by -0.0038, and train–validation accuracy gap by -0.16 pp. This is one controlled run; the result does not establish a universal ranking. The notebook generates its final interpretation dynamically from the current experiment tables.

## Running the notebook

1. Use Python 3.12 and install the dependencies:

   ```bash
   python -m pip install tensorflow==2.20.0 keras==3.16.0 numpy pandas scikit-learn matplotlib jupyter
   ```

2. Start Jupyter: `jupyter notebook` and open `Lab_04.ipynb`.
3. Select Restart Kernel and Run All. Internet is required on the first run to download the checksum-verified MNIST archive.
4. Check the final verification cell and review the figures and metrics. If the notebook is rerun and measurements change, update this README using the new result tables, and submit only the result files from that run.

## Repository layout

```text
submissions/
└── CB.SC.P2CSE26011/
    ├── Lab_04.ipynb
    ├── README.md
    └── results/
        ├── xor_boundary.png
        ├── moons_boundary.png
        ├── circles_boundary.png
        ├── mnist_confusion.png
        ├── mnist_examples.png
        ├── capacity_curves.png
        ├── experiment_results.csv
        └── additional plots and result tables
```

Fork the instructor's repository, copy the roll-number folder into submissions/, commit only your files and create a Pull Request. Do not commit the downloaded MNIST archive, cache, or Python environment.

## References

- Laboratory handout (Lab 04).
- TensorFlow/Keras API: https://keras.io/api/
- MNIST dataset: https://keras.io/api/datasets/mnist/
- Scikit-learn: https://scikit-learn.org/stable/

## AI assistance and individual review

ChatGPT assisted in creating and executing the experimental notebook and generating this README. The included numerical outputs were computed in the run, not fabricated. Before making the individual declaration, Karthika should personally inspect, reproduce and understand the implementation, check the dataset choice with the instructor, and be able to explain the architectures and findings in the viva.
