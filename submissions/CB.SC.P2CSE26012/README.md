# Lab 04 - Beyond the Perceptron: Exploring the Power of Multi-Layer Perceptrons

**Name:** Keerthana E  
**Roll Number:** CB.SC.P2CSE26012  
**Programme:** M.Tech CSE  
**Course:** 26CS738 - Deep Learning

## Objective

To understand the limitations of a single-layer Perceptron, investigate nonlinear decision boundaries using MLPs, implement handwritten digit classification and analyse the effect of model capacity and regularisation on generalisation.

## Experiments

| Exercise | Dataset | Models |
|---|---|---|
| 1 | XOR | Single-layer sigmoid classifier; MLPs with 2, 4 and 8 hidden neurons; three random seeds |
| 2 | Two Moons, Circles | Logistic Regression; 2-4-1, 2-8-1, 2-8-8-1 and 2-32-32-1 MLPs |
| 3 | MNIST | Logistic Regression and 784-128-64-10 MLP |
| 4 | MNIST | Hidden layers 8; 64; 128-64; 256-128-64; and the deepest model with 30% dropout |

## Dataset and preprocessing

- XOR: 4 examples; all used for the representational-capability experiment.
- Two Moons and Circles: 1,000 examples each; stratified 80:20 training/testing split; StandardScaler fitted only on training samples.
- MNIST: 70,000 grayscale images of shape 28 × 28, ten classes (0-9). Flattened to 784 pixel features and normalised to [0,1] by dividing by 255. A new stratified 60:20:20 partition gives 42,000 training, 14,000 validation and 14,000 test samples. Both digit classifiers and all capacity models use exactly this split. This intentionally combines the original MNIST train/test partitions before splitting, so the scores are not directly comparable to the conventional MNIST benchmark.

**Important:** The original lab handout specifies scikit-learn's 8×8 `load_digits()` dataset. MNIST is used in this revised version as requested; confirm the substitution with the instructor before submission. The official MNIST archive is downloaded automatically and checked against its SHA-256 checksum. Dataset: https://keras.io/api/datasets/mnist/

## Implementation

- TensorFlow 2.18.0, Keras 3.9.0, Python 3.11.9, NumPy 2.0.2, pandas 2.2.3, scikit-learn 1.6.1, Matplotlib.
- ReLU hidden activations; sigmoid + binary cross-entropy for binary models; softmax + sparse categorical cross-entropy for multiclass models.
- XOR: SGD (0.1) for the single layer; Adam (0.03) for the MLPs; full batch 4; 600 epochs, with extra learning rate/epoch settings and seeds 42, 7 and 21.
- Synthetic datasets: Adam (0.01), batch size 32, 150 epochs.
- MNIST: Adam (0.001), batch size 256, 12 epochs; Logistic Regression LBFGS, C=1, max 200 iterations, tolerance 0.001.
- Random seed 42, seeded mini-batch shuffling and TensorFlow deterministic operations. CPU evaluation; times vary with hardware.
- All comparisons are made using the final epoch, with no test-set tuning.

## Results (latest executed notebook)

These values match the saved outputs from the latest CPU run using TensorFlow 2.18.0 and Keras 3.9.0.

### XOR

Single layer: 25%; MLP 2: 75%; MLP 4: 100%; MLP 8: 100%. All values are training accuracy (seed 42).

### Nonlinear classification

| Model | Moons test accuracy | Circles test accuracy |
|---|---|---|
| Logistic Regression | 92.00% | 48.00% |
| MLP A | 90.00% | 99.00% |
| MLP B | 98.00% | 99.00% |
| MLP C | 96.50% | 99.00% |
| MLP D | 96.00% | 99.50% |

### Handwritten digit classification

| Model | Parameters | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| Logistic Regression | 7,850 | 91.97% | 91.85% | 91.84% | 91.84% |
| MLP 128-64 | 109,386 | 97.56% | 97.53% | 97.55% | 97.54% |

### Model capacity

| Model | Parameters | Train accuracy | Validation accuracy | Test accuracy | Train loss | Validation loss | Time (s) |
|---|---|---|---|---|---|---|---|
| A: 8 | 6,370 | 92.22% | 91.71% | 91.54% | 0.2741 | 0.2923 | 7.85 |
| B: 64 | 50,890 | 98.10% | 96.54% | 96.50% | 0.0733 | 0.1169 | 9.84 |
| C: 128-64 | 109,386 | 99.53% | 97.25% | 97.56% | 0.0213 | 0.0912 | 14.19 |
| D: 256-128-64 | 242,762 | 99.96% | 97.86% | 97.89% | 0.0033 | 0.0865 | 21.43 |
| D + dropout 0.30 | 242,762 | 99.29% | 97.64% | 97.66% | 0.0233 | 0.0916 | 23.94 |

The measured MLP-Logistic Regression accuracy difference was +5.59 percentage points. Model D achieved 97.89% test accuracy. The dropout variant changed the deeper model's test accuracy by -0.23 percentage points, but reduced its train-validation accuracy gap by 0.46 percentage points. The lowest dropout validation loss was 0.0876 at epoch 9. The notebook discusses the confusion matrices, training curves and capacity/generalisation trade-off in detail.

## How to run

1. Open a terminal in this submission folder. Create a Python 3.11 or 3.12 environment if needed.
2. Install required libraries:

   ```bash
   python -m pip install tensorflow==2.18.0 keras==3.9.0 numpy==2.0.2 pandas==2.2.3 scikit-learn==1.6.1 matplotlib notebook
   ```

3. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Open `Lab_04.ipynb` and select **Restart Kernel and Run All Cells**. The first run requires internet access to obtain MNIST. All important figures and CSV files are written to the `results/` directory. On Colab, open the notebook directly; install missing dependencies only if needed.
5. Confirm the concluding verification cell passes. Exact metrics can differ with package versions, hardware and numerical implementation. Update measured reporting if your run differs. If submitting the already-executed notebook, use the 22 files in the results/ directory from that same execution, not files from an earlier run.

## Submission structure

```text
submissions/
└── CB.SC.P2CSE26012/
    ├── Lab_04.ipynb
    ├── README.md
    └── results/
        ├── xor_boundary.png
        ├── moons_boundary.png
        ├── circles_boundary.png
        ├── confusion_matrix.png
        ├── digit_predictions.png
        ├── training_curves.png
        ├── capacity_curves.png
        ├── experiment_results.csv
        └── other plots and CSV tables
```

Fork the instructor's repository, copy this roll-number folder under `submissions/`, commit and push only your own files, and create the Pull Request. Do not upload the MNIST cache, virtual environment, or credentials.

## References

- Course Lab 04 handout.
- TensorFlow/Keras: https://www.tensorflow.org/api_docs/python/tf/keras
- MNIST: https://keras.io/api/datasets/mnist/
- Scikit-learn: https://scikit-learn.org/stable/

## AI assistance disclosure

ChatGPT was used to review the original notebook, identify missing tasks, revise the TensorFlow/Keras experiments to use MNIST, improve reproducibility, generate evaluation and reporting code, and draft this README. The notebook was executed and result files were generated. Keerthana should personally review and understand the notebook, confirm the dataset substitution is accepted, and be prepared to explain all experimental choices and results during the viva.
