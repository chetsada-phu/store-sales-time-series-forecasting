# Store Sales Forecasting
**Chetsada Phummee** | Python, LightGBM, Chronos-2, temporal validation

A 16-day daily sales forecast for the Kaggle competition [Store Sales: Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Corporación Favorita, Ecuador). The panel has 1,782 series (54 stores × 33 product families) and about 3 million historical rows. The metric is RMSLE. The notebook compares a seasonal-naive baseline, per-series Ridge and a global LightGBM with two multi-step strategies. The final forecast blends 70% recursive LightGBM with 30% Chronos-2, a pretrained time series model, and scored **0.3845** on the public leaderboard.

## Read the notebook
[Store_Sales_Forecasting.ipynb](Store_Sales_Forecasting.ipynb)

It runs end to end: data loading, exploratory analysis, data preparation and holiday features, validation design, models, a hold-out check, error analysis by family, the Chronos-2 blend, and the final submission.

The [chronos2/](chronos2/) folder has the [validation code](chronos2/Chronos2_Validation.ipynb), its score tables and the saved Chronos-2 test forecast. That validation took about five hours on a Kaggle CPU, so the main notebook loads the saved files.

## Run on Kaggle
1. Create a notebook attached to the competition data and import this notebook.
2. Turn on internet access and Run All. The notebook finds the mounted data on its own. Without the `chronos2/` folder it installs `chronos-forecasting` and runs Chronos-2, which took about 40 minutes on a Kaggle CPU.
3. The final artifact is `/kaggle/working/submission.csv`, with columns `id,sales` in test-ID order. Score tables and per-family errors are written to the same directory.

## Run locally
Use Python 3.11+ (the reference run used Python 3.13.7). From this repository root:
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Download the competition data to `data/` (see [data/README.md](data/README.md)), then open the notebook and Run All. Outputs go to `outputs/`. The dataset is not included on GitHub. Package versions and hardware can affect exact reproduction.

## Evaluation and recorded results
Three rolling origins in 2017 (30 July, 14 July and 28 June) each forecast the next 16 days under the test's information rules. Sales are known only up to the origin, while promotions, holidays and calendar features are known in advance. The model is selected on mean RMSLE over these three folds. A fourth origin, 12 June 2017 (H1), was held out from every decision and scored once at the end.

| Method | Mean RMSLE, 3 folds | H1 hold-out |
|---|---:|---:|
| Baseline: same weekday, mean of last 4 weeks on log1p | 0.4623 | 0.4281 |
| Ridge, one model per series | 0.4094 | 0.3929 |
| LightGBM global, lags ≥ 16, one model for all 16 days | 0.3954 | 0.3851 |
| LightGBM global, recursive with lags ≥ 1 | **0.3847** | **0.3806** |

The ranking is the same on the hold-out. The recursive model's gain over the baseline is smaller on H1 (0.048) than in cross-validation (0.078), so the cross-validation numbers are somewhat optimistic. Sales lags and rolling features are built only from data up to the origin. In the recursive model, days after the origin use the model's own forecasts.

The notebook also lists experiments that did not pass a 0.002 improvement threshold fixed before each run: a direct 16-model strategy, a linear-trend hybrid, last-year features, school-calendar features, XGBoost, Tweedie and Poisson objectives, ETS blends, and different tree counts.

### Chronos-2 blend
Chronos-2 is used without fine-tuning. It reads each series' sales history, promotions and holidays. Six blends were compared on the three folds, under a rule fixed before the run: the best had to improve on LightGBM by at least 0.002. It was then checked on two origins not used for that choice, 11 and 27 May 2017.

| Method | Mean RMSLE, 3 folds | Mean RMSLE, 2 confirmation origins |
|---|---:|---:|
| Recursive LightGBM | 0.3848 | 0.3994 |
| Chronos-2, sales only | 0.4115 | 0.4207 |
| Chronos-2 with promotions and holidays | 0.3988 | 0.4149 |
| 30% Chronos-2 with covariates + 70% LightGBM | **0.3811** | **0.3937** |

Chronos-2 loses to LightGBM alone, but the blend wins on all five origins. LightGBM scores 0.3848 here and 0.3847 in the table above because this run was on Kaggle and the other was local.

## Verification of this edition
The notebook was executed end to end locally on 15 December 2026 in 3.3 minutes, using the saved Chronos-2 forecast. The generated `submission.csv` passed checks for exactly 28,512 rows, columns `id,sales`, unique IDs matching the test file, and finite non-negative predictions. Its predictions match the file submitted to Kaggle to within 0.001 units on every row.

## Kaggle submission
| Submission | Public leaderboard |
|---|---:|
| Baseline | 0.45914 |
| LightGBM, lags ≥ 16 | 0.40821 |
| Recursive LightGBM | 0.39653 |
| Recursive LightGBM + 30% Chronos-2 | **0.3845** |

These are public leaderboard scores for an ongoing getting-started competition, not a final ranking.

## Limits
Three folds and one hold-out are a small sample, and the history window, tree count and multi-step strategy were all chosen on the same folds. The blend was not scored on H1, and its leaderboard gain (0.0120) is larger than its validation gains (0.0036 and 0.0057) for reasons the public data cannot show. An overlap between this dataset and Chronos-2's pretraining data was not checked. None of the folds covers the drop after the Sierra school-supplies peak, which is where the test window falls. `onpromotion` counts promoted items but not discount depth or advertising, and sales are capped by stock, so observed sales are not unconstrained demand.

## Attribution
Data: Kaggle competition, subject to its terms. School calendars come from Ecuador's Ministry of Education. Method references: Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, plus the LightGBM, scikit-learn and pandas documentation. Chronos-2: [amazon/chronos-2](https://huggingface.co/amazon/chronos-2), Apache 2.0.
