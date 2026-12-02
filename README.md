# Store Sales Time Series Forecasting
**Chetsada Phummee** | Python, LightGBM, Ridge, XGBoost, ETS

A 16-day daily sales forecast for the Kaggle competition [Store Sales: Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) (Corporación Favorita, Ecuador). The panel has 1,782 series (54 stores × 33 product families), and the metric is RMSLE. The work goes from EDA through validation design, baselines, a linear model, a global LightGBM, multi-step strategies, a hybrid model and error analysis. The final model is a recursive LightGBM that scores 0.39653 on the public leaderboard, against 0.45914 for a seasonal-naive baseline.

Notebook commentary is mostly in Thai. Code, comments and figure labels are in English.

## Read the notebooks
| Notebook | Content |
|---|---|
| [01](01_eda_part1.ipynb) to [04](04_eda_part4_oil_holidays.ipynb) | EDA: data coverage, trend, day-of-week, zero sales, promotions, oil, holidays, the April 2016 earthquake |
| [05](05_stage2_validation.ipynb) | Validation design: rolling-origin folds, and why a random split looks too good |
| [06](06_stage3_baselines.ipynb) | Baselines: naive, seasonal naive, moving averages |
| [07](07_stage4_ridge.ipynb) | Ridge: global, per family, per series |
| [08](08_stage5_lightgbm.ipynb) | Global LightGBM with lags ≥ 16, rolling stats, promotions, holidays |
| [09](09_stage6_multistep.ipynb) | Multi-step: single model vs direct (16 models) vs recursive |
| [10](10_stage7_hybrid.ipynb) | Hybrid: linear trend + LightGBM on residuals |
| [11](11_stage8_tuning_holdout.ipynb) | Error analysis against a Poisson noise floor, small tuning, one-time hold-out |
| [12](12_extra_back_to_school.ipynb) to [15](15_extra_ets.ipynb) | Extra experiments: school-start dates, XGBoost, Tweedie/Poisson loss, ETS ensembles |
| [eda.ipynb](eda.ipynb) | A longer reference EDA |

## Run locally
Use Python 3.11+ (the reference run used Python 3.13.7). From the repository root:
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Download the competition data to `data/` (see [data/README.md](data/README.md)). Then:
```sh
python3 make_submission_recursive.py     # final model -> submissions/submission_lgbm_recursive_stage6.csv
python3 make_submission_lgbm.py          # lag >= 16 model -> submissions/submission_lgbm_stage5.csv
python3 make_submission_baseline.py      # baseline -> submissions/submission_baseline_dow_ma4_log.csv
```
The three CSVs that were submitted are included in [submissions/](submissions). The dataset is not included. Package versions and hardware can change exact results.

## Evaluation
Validation uses three rolling origins in 2017: F1 (30 July), F2 (14 July) and F3 (28 June). Each predicts the next 16 days under the same information rules as the test. Sales, transactions and oil are known only up to the origin, while promotions, holidays and calendar features are known in advance. The reported score is the mean RMSLE over F1-F3.

A hold-out origin, H1 (12 June 2017), was kept out of every decision and opened once, after the final model was fixed.

Training rows exclude days before a store opened or a family started selling, runs of 28 or more zero days, store-closed days and the earthquake month. Models train on log1p(sales), and predictions are converted back with expm1.

## Recorded results
| Model | Mean RMSLE F1-F3 |
|---|---:|
| Baseline: same weekday, mean of last 4 weeks on log1p | 0.462 |
| Ridge, one model per series (trend, calendar, Fourier, promotions) | 0.409 |
| LightGBM global, lags ≥ 16, 2 years of history | 0.391 |
| LightGBM, direct (16 models, model *h* uses lags ≥ *h*), 1 year of history | 0.389 |
| LightGBM, recursive (lags ≥ 1, one day at a time), 1 year of history | 0.385 |

On the H1 hold-out, the baseline scored 0.428, the lag ≥ 16 LightGBM 0.385 and the recursive LightGBM 0.381. The ranking matches cross-validation. The recursive model's margin over the baseline is smaller on H1 (0.047) than in cross-validation (0.077), so the cross-validation numbers overstate the gain somewhat.

### Things that did not help
Apart from the hybrid, each experiment had a rule fixed before it ran: adopt the change only if mean RMSLE over F1-F3 improves by at least 0.002. None passed, and the hybrid was worse on every fold.

| Experiment | Change vs recursive LightGBM |
|---|---:|
| Hybrid: per-series linear trend + LightGBM on residuals | +0.013 to +0.027 |
| Same-period-last-year features | +0.002 |
| Days-to-school-start feature, using official start dates | −0.0001 (5 folds) |
| XGBoost (level-wise or leaf-wise) | +0.0002 |
| LightGBM + XGBoost average | −0.0015 |
| Tweedie / Poisson objective | +0.021 to +0.055 |
| ETS per series / 80:20 blend with LightGBM | +0.044 / +0.0006 |
| 400 or 1,000 trees instead of 690 | +0.0013 / −0.0006 |

The error analysis points to two sources for most of what is left. Low-volume families are noisy, and a swing of a few units a day is a large error on the log scale. The other source is missing from the data: how strong each promotion campaign was. The 2017 school-supplies peak came about a month earlier than in 2016. School start dates were almost the same in both years (5 September 2016, 4 September 2017). What moved was the promotion campaign.

## Kaggle submissions
| File | Mean RMSLE F1-F3 | Public score |
|---|---:|---:|
| `submission_lgbm_recursive_stage6.csv` (final) | 0.385 (1-year history) | 0.39653 |
| `submission_lgbm_stage5.csv` | 0.391 | 0.40821 |
| `submission_baseline_dow_ma4_log.csv` | 0.462 | 0.45914 |

The submission scripts train on 2 years of history up to 15 August 2017 with 690 trees. They force series with zero sales in the last 30 days, and in the same 16 days last year, to zero.

## Limits
- There are only three cross-validation folds, and the history window, tree count and multi-step strategy were all chosen on them. The H1 hold-out and the leaderboard both point to some optimism in the CV scores.
- None of the folds covers the decline after the Sierra school-supplies peak, which is where the test window sits.
- `onpromotion` counts promoted items. It does not record discount depth or advertising, and sales are capped by stock, so observed sales are not unconstrained demand.
- Notebook 16 (Optuna tuning with nested folds) was started and cancelled, so it is not included.

## Attribution
Data: Kaggle competition, subject to its terms. School calendars come from Ecuador's Ministry of Education. Method references: Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, and the LightGBM, XGBoost and statsmodels documentation.
