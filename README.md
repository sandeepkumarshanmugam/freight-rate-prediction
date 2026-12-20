# Freight Rate Prediction

My solution for the Spotter Machine Learning Engineer assessment. It predicts the posted rate of 12,000 freight loads from November and December 2025, using 48,000 labelled loads from January to October 2025.

The final model is LightGBM, trained on the log of the rate.

## Results

Each test month was predicted by a model trained only on the months before it (June to October 2025).

| Model | Average median error | October median error | Average MAE |
|---|---|---|---|
| Baseline (lane median rate per mile x distance) | 3.83% | 3.03% | $164 |
| CatBoost | 2.50% | 2.55% | $125 |
| **LightGBM (final)** | **2.27%** | **2.05%** | **$119** |

The full explanation is in [report/Freight_Rate_Report.pdf](report/Freight_Rate_Report.pdf).

## Setup

I used Python 3.12. Run these commands from the main folder.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` and forward slashes in the commands below.

### Data

The data files provided by Spotter are not included in this public repository. Copy them from the assessment ZIP into the `data/` folder with these names:

| File in the ZIP | Copy to |
|---|---|
| `train-test.csv` | `data/train_test.csv` |
| `validation.csv` | `data/validation.csv` |
| `validation-predictions-template.csv` | `data/validation_predictions_template.csv` |

`data/december_chart_inputs.csv` is already here, with my predictions filled in.

## Run

**1. Make the predictions**

```powershell
.\.venv\Scripts\python src\predict.py
```

This trains the final model on January to October, writes `validation_predictions.csv`, and fills the `predicted_rate` column in `data/december_chart_inputs.csv`.

**2. Check the files and make the December chart**

```powershell
.\.venv\Scripts\python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The chart is saved as `scorer_results/candidate_december.png`.

**3. Run the backtest (optional, takes about 10 minutes)**

```powershell
.\.venv\Scripts\python src\backtest.py
```

This compares the baseline, CatBoost and LightGBM, and writes `report/backtest_results.csv`.

## Project structure

```
data/                        input files (see Data above)
notebooks/01_eda.ipynb       data exploration (needs Jupyter: pip install jupyter)
src/pipeline.py              loading, cleaning, features and model settings
src/backtest.py              monthly backtest of the three models
src/predict.py               final model and predictions
score.py                     scorer provided by Spotter
validation_predictions.csv   final predictions
scorer_results/              December chart
report/                      report, backtest results and figures
```
