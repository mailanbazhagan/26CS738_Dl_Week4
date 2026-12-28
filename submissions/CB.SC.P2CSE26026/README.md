# Lab 04 · Beyond the Perceptron
**S Sasi Raj Madesh** · **CB.SC.P2CSE26026**  
26CS738 Deep Learning · M.Tech CSE

## Reproduce the experiments
Open Lab_04.ipynb in VS Code or Jupyter with a Python 3.12 kernel. In a fresh environment run the commands below, then run all cells from the notebook directory. No external dataset downloads or GPU are needed.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8 scikit-learn==1.8.0 ipykernel
```

The recorded run used PyTorch 2.16.0+cpu and one CPU thread. XOR uses seeds 0–4. Other experiments use seed 42. Timings and near-threshold linear predictions can vary by platform. Re-running replaces the plots and CSVs in results/.

## Findings
| Exercise | Observation |
|---|---|
| XOR | Width 2 solved 4/5 starts. Widths 8, 16 and 32 solved 5/5. |
| Nonlinear boundaries | Moons reached 99.5% with 8 × 8. Circles reached 99% with 8 units. |
| Digits | Logistic regression scored 95.56% and the 128/64 MLP scored 96.39%. |
| Capacity | A 256/128/64 network with 20% dropout scored 97.50% on the same 360 test images. |

![Decision regions for two moons](results/moons_boundary.png)

## Results guide
The notebook contains methods, equations, interpretation and reflection. The results folder includes all plots, per-seed predictions, synthetic scores, digit metrics, confusion matrices (true rows, predicted columns, digits 0–9), training times and epoch histories. Accuracy values in CSV files are fractions.

## AI assistance
ChatGPT assisted with code, execution, plots, numerical checks and drafting the explanations. See the notebook for references and experimental limitations.
