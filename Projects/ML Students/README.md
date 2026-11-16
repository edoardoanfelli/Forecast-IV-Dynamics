# Advanced Delta Hedging and Implied Volatility Surface Dynamics

Machine-learning project on option hedging and implied-volatility forecasting.
The brief is [`Instructions.pdf`](Instructions.pdf) and is organised in five tasks:

1. Data preprocessing, feature engineering and chronological (rolling-window) splitting
2. Regime identification and classification
3. Implied-volatility innovation modelling via regression
4. Delta-hedging enhancement via vega-scaled innovations
5. Multi-task combined neural network

The methodology follows Bloch and Jafarov (2026a, 2026b). Task 1 is implemented; the other tasks
build on the same package.

## Layout

```
src/ivhedge/         Python package shared by every task
  config.py          paths and constants (filters, window lengths, feature list)
  sessions.py        NYSE trading sessions, to find the days missing from the file
  data.py            raw file -> modelling panel (pairing, filters, validation, cache)
  features.py        feature engineering and standardisation on the training window
  splits.py          rolling 36-month training / next-month test protocol
  plotting.py        chart style
notebooks/           one script per task, in `# %%` cell format
results/             tables and figures written by the scripts
data/                raw and derived data (not tracked)
```

## Data

SPY option panel, January 2010 – December 2019, released with Arratia et al. (2025):
<https://github.com/daou1997/Volatility_Forecasting_DSM>
(`Data/option_dataset.parquet.gzip`, about 23 MB).

The file is not redistributed in this repository. Download it into `data/raw/` from this folder:

```bash
mkdir -p data/raw
curl -L -o data/raw/option_dataset.parquet.gzip \
  https://raw.githubusercontent.com/daou1997/Volatility_Forecasting_DSM/main/Data/option_dataset.parquet.gzip
```

The panel has 922,180 rows (438,016 calls, 484,164 puts) over 2,491 days and 120 months.
Each row is one option on one trading day `t`:

| Column | Meaning |
| --- | --- |
| `QUOTE_DATE` | trading day `t` |
| `option_id` | `C`/`P`, expiry and strike, e.g. `C_20100115_109.0` |
| `EXPIRE_UNIX`, `STRIKE` | contract terms |
| `IV`, `DELTA` | implied volatility and delta at `t` (puts have negative delta) |
| `DTE` | calendar days to expiry at `t` |
| `MID` | option mid price at `t` |
| `UNDERLYING_LAST` | SPY price at `t` |
| `BidAskSpread`, `VOLUME` | bid-ask spread relative to the mid price and volume (contracts) at `t` |
| `VIX`, `1Y_US` | VIX level and 1-year US Treasury yield (percent) at `t` |
| `SPY_LOG_RET` | `ln(S_t / S_{t-1})`, the return already observed at `t` |
| `IV_DELTA` | `IV_{t+1} - IV_t`, the change to the next trading day (the target) |
| `IV_LOG_RET` | `ln(IV_{t+1} / IV_t)` |

So every feature in a row is known at `t`, while `IV_DELTA` looks one trading day ahead.

The file was filtered before being released: it only holds quotes with
`0.15 <= abs(DELTA) <= 0.85`, a volume between 21 and 999 contracts and a spread of at most 10%.
The moneyness filter of the brief (`0.05 <= abs(DELTA) <= 0.95`) therefore removes nothing, and the
most traded contracts (1,000 or more a day) are absent.

## Task 1 in short

The modelling panel pairs each row with the same option on the next trading day, so that the
innovation of the implied volatility, the move of the underlying and the move of the option price
are measured over the same interval. The next-day price and the vega are not in the file: the first
comes from the pairing, the second is computed from the quoted delta.

| Step | Rows left |
| --- | ---: |
| Raw file | 922,180 |
| Market open (three days with stale quotes removed) | 921,776 |
| `DTE > 14` | 863,397 |
| Same option quoted on the next day in the file | 511,027 |
| No trading session missing in between | 508,084 |
| Move of the underlying agrees with the index return | 506,434 |
| Features available (warm-up of the rolling window) | 505,627 |

The last checks reject 26 of the 2,487 daily steps. In 16 of them the file misses at least one NYSE
session (27 sessions in all), so the pair would span more than one trading day; in the other 10 the
quoted move of the underlying differs from the official index return by more than 0.2%.

After the pairing the panel is close to the sample of the reference papers without being identical:
511,027 rows against 510,044, with the same average absolute delta (0.4961 for calls and 0.4062 for
puts). The papers cite the same source, so the data are very likely the same, but the exact
selection behind their count is not documented.

Features, all dated `t`: lagged index log return, absolute delta, squared delta, days to expiry, VIX
and the rolling volatility-of-volatility. The papers do not spell out the latter; here it is the
standard deviation, over 21 trading days, of the average innovation of the implied volatility
across the panel, each innovation entering on the day it is realised.

Protocol: 36 calendar months of training, the following month out of sample, rolled one month at a
time. 120 months give 84 test months, January 2013 to December 2019, with 416,572 out-of-sample
observations. Features are centred on the median and scaled by the standard deviation of each
training window only, as in Bloch and Jafarov (2026b).

## Known limits of the sample

**The sample is selected on the outcome.** The features never look ahead, but whether a row exists
does: the option must be in the file on the next session too, and the file drops it on the days on
which its absolute delta leaves 0.15–0.85 or its volume leaves 21–999. Near the delta bounds the
share of rows that survive the pairing depends on the move of the index between the two days:

| Type, `abs(DELTA)` at `t` | index below −1% | −1% to 0 | 0 to 1% | above 1% |
| --- | ---: | ---: | ---: | ---: |
| Call, 0.15–0.20 | 10% | 36% | 58% | 63% |
| Call, 0.30–0.50 | 64% | 65% | 65% | 66% |
| Call, 0.80–0.85 | 61% | 52% | 34% | 12% |
| Put, 0.15–0.20 | 62% | 59% | 40% | 19% |
| Put, 0.30–0.50 | 63% | 64% | 63% | 63% |
| Put, 0.80–0.85 | 15% | 31% | 51% | 61% |

Between 0.30 and 0.70 the share is nearly flat (59–66%), so any result on the whole panel should be
read next to the same result on that core. The full table is `results/task1/pairing_rates.csv`. The
reference papers work with an almost identical sample, so the caveat presumably applies to their
figures as well.

**Expiry filter.** `DTE` carries a one-hour daylight-saving offset, so 339 contracts with exactly 14
calendar days left appear as 14.04 and pass `DTE > 14`, as they do with the snippet of the brief.

**Interest rate.** The bond market is closed on a few trading days; the last published 1-year yield
is carried forward on them.

## Environment

Python 3.12 with the packages in [`requirements.txt`](../../requirements.txt) at the repository root.
The virtual environment is kept outside the repository, so that it never ends up in a cloud-synced folder.
From the repository root:

```bash
python3.12 -m venv ~/.venvs/ml-forecast-iv
~/.venvs/ml-forecast-iv/bin/pip install -r requirements.txt
~/.venvs/ml-forecast-iv/bin/pip install -e "Projects/ML Students"
```

In VS Code, open the repository root and install the recommended extensions (Python and Jupyter);
the interpreter is selected by `.vscode/settings.json`.

## Running

Each script in `notebooks/` runs cell by cell in VS Code (`Run Cell` above each `# %%`) or from the
command line, from this folder:

```bash
~/.venvs/ml-forecast-iv/bin/python notebooks/01_data_and_splits.py
```

The Task 1 script also refreshes the panel cached in `data/processed/`, which the other tasks read:
run it again after changing `config.py`, `data.py` or `features.py`.

## References

Local copies are in `../Forecast IV Dynamics/References/`; only the two with an open licence
(Arratia et al., Hull and White) are tracked by git.

- Bloch, D. and Jafarov, I. (2026a). Neural-gated multi-state transition frameworks for semi-parametric convex hedging. Working paper, SSRN 6863858.
- Bloch, D. and Jafarov, I. (2026b). A bounded double-gated framework for implied-volatility dynamics: structural anchoring and regime-specialised neural learning. Working paper, SSRN 7651539.
- Arratia, A., El Daou, M., Kagerhuber, J. and Smolyarova, Y. (2025). Examining challenges in implied volatility forecasting: a critical review of data leakage and feature engineering combined with high-complexity models. *Computational Economics*.
- Cao, J., Chen, J. and Hull, J. (2020). A neural network approach to understanding implied volatility movements. *Quantitative Finance*, 20(9), 1405–1413.
- Hull, J. and White, A. (2017). Optimal delta hedging for options. *Journal of Banking and Finance*, 82, 180–190.
