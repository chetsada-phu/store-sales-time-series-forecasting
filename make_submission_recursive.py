"""Stage 6 recursive submission.

Same recipe as make_submission_lgbm.py (2 years of history, 690 trees, same training-row rules and zero rule),
except the sales features start from lag 1 instead of lag 16:
- lags 1-7 and 14, 21, 28, 35, 42; rolling stats and zero share start from yesterday; dow_mean4 = lags 7, 14, 21, 28
Forecast one day at a time: predict Aug 16, write the prediction into the sales table as if it were real,
rebuild the features for Aug 17, and so on until Aug 31.
Validated in 09_stage6_multistep.ipynb (mean F1-F3 0.385 with 1 year of history vs 0.395 for lag >= 16).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path

DATA = Path('data')
OUT = Path('submissions')
ORIGIN = pd.Timestamp('2017-08-15')
HORIZON = 16
WINDOW_DAYS = 730
N_TREES = 690
L = 1                                   # most recent sales lag the model may use
QUAKE = ('2016-04-16', '2016-05-16')

train = pd.read_csv(DATA / 'train.csv', parse_dates=['date'])
test = pd.read_csv(DATA / 'test.csv', parse_dates=['date'])
stores = pd.read_csv(DATA / 'stores.csv')
holidays = pd.read_csv(DATA / 'holidays_events.csv', parse_dates=['date'])

for df in (train, test):
    df['series'] = df.store_nbr.astype(str) + '|' + df.family
SERIES = np.array(sorted(train.series.unique()))
ser_store = pd.Series([int(s.split('|')[0]) for s in SERIES], index=SERIES)
ser_family = pd.Series([s.split('|')[1] for s in SERIES], index=SERIES)

TRAIN_DAYS = pd.date_range(train.date.min(), ORIGIN)
ALL_DAYS = pd.date_range(train.date.min(), test.date.max())
TEST_DAYS = pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=HORIZON)

# sales known only up to the origin; Christmas days missing in the data -> 0 (stores closed)
sales = train.pivot(index='date', columns='series', values='sales').reindex(index=TRAIN_DAYS, columns=SERIES).fillna(0)
promo = pd.concat([train, test]).pivot(index='date', columns='series', values='onpromotion') \
          .reindex(index=ALL_DAYS, columns=SERIES).fillna(0)

opening = train[train.sales > 0].groupby('store_nbr').date.min()
fam_start = train[train.sales > 0].groupby('family').date.min()


def to_series_columns(store_wide):
    out = store_wide.reindex(columns=ser_store.values)
    out.columns = SERIES
    return out


# holidays per (date, store)
h = holidays.copy()
is_off = ((h.type == 'Holiday') & ~h.transferred) | h.type.isin(['Transfer', 'Bridge'])
h['feature'] = np.select(
    [is_off & (h.locale == 'National'), is_off & (h.locale != 'National'), h.type == 'Additional', h.type == 'Event'],
    ['day_off_national', 'day_off_subnational', 'additional', 'event'], default='')
h = h[h.feature != '']
nat = h[h.locale == 'National'][['date', 'feature']].merge(stores[['store_nbr']], how='cross')
reg = h[h.locale == 'Regional'].merge(stores, left_on='locale_name', right_on='state')[['date', 'feature', 'store_nbr']]
loc = h[h.locale == 'Local'].merge(stores, left_on='locale_name', right_on='city')[['date', 'feature', 'store_nbr']]
HOL = ['day_off_national', 'day_off_subnational', 'additional', 'event']
hol_sd = pd.concat([nat, reg, loc]).drop_duplicates()
HOL_WIDE = {c: to_series_columns(hol_sd[hol_sd.feature == c].assign(v=1.0)
                                 .pivot_table(index='date', columns='store_nbr', values='v', aggfunc='max')
                                 .reindex(index=ALL_DAYS, columns=stores.store_nbr).fillna(0)) for c in HOL}

store_info = stores.set_index('store_nbr')
CATS = ['store_nbr', 'family_code', 'store_type', 'cluster']
CAL = ['dayofweek', 'day', 'month', 'payday_mid', 'payday_end']
PROMO = ['onpromotion', 'promo_lag1', 'promo_lag2', 'promo_lag3', 'promo_lead1']
LAG_DAYS = list(range(L, L + 7)) + [7 * k for k in range(1, 7) if 7 * k > L + 6]
ROLL = ['roll7', 'roll14', 'roll28', 'roll56', 'std28', 'dow_mean4', 'zero_share28']
FEATURES = CATS + CAL + HOL + PROMO + [f'lag{k}' for k in LAG_DAYS] + ROLL


def build_features(start, end, sales_df):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = pd.date_range(start, end)
    span = pd.date_range(start - pd.Timedelta(days=L + 130), end)
    s = sales_df.reindex(span)
    log_s = np.log1p(s)
    before = (span.values[:, None] < ser_store.map(opening).values[None, :]) | \
             (span.values[:, None] < ser_family.map(fam_start).values[None, :])
    lag_base = log_s.mask(before)
    lag_base.loc[QUAKE[0]:QUAKE[1]] = np.nan

    wide = {f'lag{k}': lag_base.shift(k) for k in LAG_DAYS}
    past = lag_base.shift(L)
    for w in (7, 14, 28, 56):
        wide[f'roll{w}'] = past.rolling(w, min_periods=max(2, w // 4)).mean()
    wide['std28'] = past.rolling(28, min_periods=7).std()
    first_dow = 7 * int(np.ceil(L / 7))
    wide['dow_mean4'] = pd.concat([lag_base.shift(first_dow + 7 * j) for j in range(4)]).groupby(level=0).mean()
    wide['zero_share28'] = (s == 0).astype(float).where(s.notna()).shift(L).rolling(28).mean()
    p = promo.reindex(span)
    wide['onpromotion'] = p
    for k in (1, 2, 3):
        wide[f'promo_lag{k}'] = p.shift(k)
    wide['promo_lead1'] = promo.shift(-1).reindex(span)
    for c in HOL:
        wide[c] = HOL_WIDE[c].reindex(span)
    wide['y'] = log_s
    wide['store_total'] = to_series_columns(s.T.groupby(ser_store.values).sum(min_count=1).T)

    n_d, n_s = len(days), len(SERIES)
    out = pd.DataFrame({'date': np.repeat(days.values, n_s), 'series': np.tile(SERIES, n_d)})
    for name, w in wide.items():
        out[name] = w.reindex(days).values.astype('float32').ravel()
    out['store_nbr'] = np.tile(ser_store.values, n_d)
    out['family_code'] = np.tile(pd.Categorical(ser_family).codes, n_d)
    out['store_type'] = np.tile(pd.Categorical(store_info.loc[ser_store.values, 'type']).codes, n_d)
    out['cluster'] = np.tile(store_info.loc[ser_store.values, 'cluster'].values, n_d)
    d = pd.DatetimeIndex(out.date)
    out['dayofweek'] = d.dayofweek
    out['day'] = d.day
    out['month'] = d.month
    out['payday_mid'] = d.day.isin([15, 16, 17]).astype('int8')
    out['payday_end'] = (d.is_month_end | d.day.isin([1, 2])).astype('int8')
    out['active'] = ((d >= ser_store.map(opening).reindex(out.series).values) &
                     (d >= ser_family.map(fam_start).reindex(out.series).values))
    return out


def long_zero_runs(origin, window_days, min_len=28):
    block = (sales.loc[origin - pd.Timedelta(days=window_days - 1):origin] == 0).values
    mask = np.zeros_like(block)
    for j in range(block.shape[1]):
        col = block[:, j].astype(int)
        edges = np.flatnonzero(np.diff(np.r_[-1, col, -1]) != 0)
        lengths = np.diff(edges)
        mask[:, j] = (col == 1) & (np.repeat(lengths, lengths) >= min_len)
    return mask.ravel()


print('building training features ...')
hist = build_features(ORIGIN - pd.Timedelta(days=WINDOW_DAYS - 1), ORIGIN, sales)
keep = (hist.active.values & (hist.store_total.values > 0)
        & ~long_zero_runs(ORIGIN, WINDOW_DAYS) & ~hist.date.between(*QUAKE).values)
tr = hist[keep]
print(f'train rows: {len(tr):,}')

PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=8, verbose=-1, seed=0)
print(f'training LightGBM with {N_TREES} trees ...')
model = lgb.train(PARAMS, lgb.Dataset(tr[FEATURES], tr.y, categorical_feature=CATS), num_boost_round=N_TREES)
del hist, tr

# zero rule: zero in the last 30 days AND zero in the same 16 days last year
last30 = sales.loc[ORIGIN - pd.Timedelta(days=29):ORIGIN].sum()
last_year = sales.loc[TEST_DAYS[0] - pd.Timedelta(days=364):TEST_DAYS[-1] - pd.Timedelta(days=364)].sum()
dead = set(SERIES[((last30 == 0) & (last_year == 0)).values])
print(f'series forced to zero: {len(dead)}')

# recursive forecast: each day's prediction becomes known "sales" for the next day
sales_known = sales.copy()
out = []
for d in TEST_DAYS:
    row = build_features(d, d, sales_known)
    if d == TEST_DAYS[-1]:
        row['promo_lead1'] = np.nan                     # Sep 1 promotions are unknown
    pred = np.expm1(model.predict(row[FEATURES])).clip(0)
    pred[row.series.isin(dead).values] = 0
    sales_known.loc[d] = pred
    out.append(pd.DataFrame({'date': d, 'series': row.series.values, 'sales': pred}))
    print(f'{d.date()}: total predicted {pred.sum():,.0f}')
pred = pd.concat(out, ignore_index=True)

submission = test[['id', 'date', 'series']].merge(pred, on=['date', 'series'], how='left')
assert submission.sales.notna().all() and len(submission) == len(test)
OUT.mkdir(exist_ok=True)
path = OUT / 'submission_lgbm_recursive_stage6.csv'
submission[['id', 'sales']].to_csv(path, index=False)
print(f'wrote {path} ({len(submission):,} rows)')
