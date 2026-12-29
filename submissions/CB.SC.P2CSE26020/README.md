# Lab 04 — Beyond the perceptron

26CS738 Deep Learning, M.Tech. CSE

**Name** Nandana K              
**Roll number**  CB.SC.P2CSE26020

The notebook compares a perceptron, logistic regression and multi-layer perceptrons on XOR, two moons, concentric circles and handwritten digits. It also tests what changes when a digit network is wider, deeper or stopped early.

## Running the notebook

1. Open [Lab_04.ipynb](Lab_04.ipynb) in Google Colab or Jupyter using Python 3. The included cells already show the outputs of the recorded CPU run.
2. Use a CPU runtime with PyTorch, NumPy, pandas, scikit-learn, Matplotlib and IPython. The four XOR cases are in the notebook. Scikit-learn supplies the other data. No external data downloads or Drive mount are needed.
3. Run all cells in order. They create a local `results/` directory and replace the corresponding PNG and CSV files there. In Colab, any regenerated files remain in the runtime until downloaded.
4. Compare the final metrics with the saved tables below. The main seed is 42. The additional XOR trials use seeds 0 through 9. Times depend on the CPU and library versions.

The recorded run used Python 3.12.16, PyTorch 2.8.0+cpu, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib 3.10.8. Exact scores may vary across environments.

## Main findings

| Experiment | Result from this run |
|---|---|
| XOR | The perceptron classified 2 of 4 pairs correctly. Each tanh MLP fitted all four with seed 42. The 2-unit model solved it in 4 of 10 additional trials. |
| Two moons | Logistic regression reached 92.00% test accuracy. Models B, C and D reached 99.00%. |
| Circles | Logistic regression reached 48.50%. The 8-unit and 8–8 models both reached 98.50%. |
| Digits | Logistic regression classified 346 of 360 test digits correctly. The 128–64 MLP classified 349 correctly. Seven of its 11 mistakes involved confusion between 1 and 8. |
| Capacity | The 256–128–64 model reached 97.50% test accuracy. The 128–64 model had the lowest final validation loss among the four fixed-length runs. Early stopping saved 30 epochs on the latter without changing its test accuracy. |

## Results

- **XOR** — [predictions](results/xor_predictions.csv), [initialisation trials](results/xor_seeds.csv) and [boundaries](results/xor_boundary.png)
- **Synthetic data** — [training and test scores](results/synthetic_results.csv), [moons](results/moons_boundary.png) and [circles](results/circles_boundary.png)
- **Digits** — [class counts](results/digit_distribution.csv), [training samples](results/digit_samples.png), [metrics](results/digit_metrics.csv), [test predictions](results/digit_predictions.csv), [confusion matrices](results/confusion_matrix.png) and [test examples](results/digit_examples.png)
- **Capacity** — [experiment table](results/experiment_results.csv), [training history](results/learning_curves.csv) and [loss curves](results/learning_curves.png)

Accuracy, precision, recall and F1 are fractions in the CSV files. Confusion matrix rows represent true labels and columns represent predictions. The early-stopping row shows metrics at the restored epoch and time for the whole run.

## AI assistance

ChatGPT generated and executed the code, checked the results, produced the figures and drafted the written analysis, reflection and README. References are in section 9 of the notebook.
