"""Stage 3 baseline submission: dow_ma4_log.

For each day in the 16-day horizon, predict the mean of log1p(sales) on the same weekday
over the 4 most recent known weeks, then convert back with expm1.
Day h of the horizon starts from lag 7 * ceil(h / 7), so only sales up to 2017-08-15 are used.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ORIGIN = pd.Timestamp('2017-08-15')
HORIZON = 16

train = pd.read_csv('data/train.csv', parse_dates=['date'])
test = pd.read_csv('data/test.csv', parse_dates=['date'])
for df in (train, test):
    df['series'] = df.store_nbr.astype(str) + '|' + df.family

sales = train.pivot(index='date', columns='series', values='sales')
sales = sales.reindex(pd.date_range(sales.index.min(), ORIGIN)).fillna(0)   # Christmas -> 0
log_sales = np.log1p(sales)

rows = {}
for h, day in enumerate(pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=HORIZON), start=1):
    first_lag = 7 * int(np.ceil(h / 7))
    same_weekday = [day - pd.Timedelta(days=first_lag + 7 * j) for j in range(4)]
    rows[day] = np.expm1(log_sales.loc[same_weekday].mean()).clip(lower=0)

pred = pd.DataFrame(rows).T
pred.index.name = 'date'
pred = pred.stack().rename('sales').reset_index()

submission = test[['id', 'date', 'series']].merge(pred, on=['date', 'series'], how='left')
Path('submissions').mkdir(exist_ok=True)
path = Path('submissions/submission_baseline_dow_ma4_log.csv')
submission[['id', 'sales']].to_csv(path, index=False)
print(f'wrote {path} ({len(submission):,} rows)')
