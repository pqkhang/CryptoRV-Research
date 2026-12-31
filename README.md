# What Really Improves Intraday Cryptocurrency Volatility Forecasts?

Code, forecasts and result tables for the paper *What Really Improves Intraday Cryptocurrency Volatility Forecasts? A Leakage-Controlled Ablation of Seasonality, Decomposition, News Text and Forecast Combination*.

## Quick check (no GPU, about one minute)

The saved forecasts are enough to recompute the tests and to rebuild Tables 2–4 and Fig. 1.

```bash
pip install -r requirements.txt
python scripts/harx_vs_cold_gru.py
python scripts/original_families.py
python scripts/make_tables_and_figure.py     # writes paper_output/
```

## Contents

| Path | Content |
|---|---|
| `notebooks/01_main_study.ipynb` | Downloads the data, builds the features, trains the main models (BTC in periods A and B, ETH and SOL in period A) |
| `notebooks/02_additional_models.ipynb` | HAR-DS, sentiment, asset-tagged news, ETH and SOL in period B, cost, news simulation, hyperparameter check |
| `notebooks/03_revision_experiments.ipynb` | Models added in review: HAR-D+, HAR-X, XGB-DS, seasonal 2×2×2 design, cold starts, hold-out year; sensitivity checks |
| `scripts/stats_utils.py` | DM-HLN test, Holm correction, stationary bootstrap |
| `scripts/original_families.py` | Tests with the contrast families of notebooks 01 and 02 |
| `scripts/harx_vs_cold_gru.py` | HAR-X vs GRU-E-cold and GRU-E-cold vs ENS-Mean |
| `scripts/make_tables_and_figure.py` | Tables 2–4 and Fig. 1 |
| `forecasts/` | Out-of-sample forecasts of log RV for the six 2025 runs |
| `results/phase2_summary.xlsx` | All contrasts, hold-out results, block-length and Newey–West sensitivity, joint bootstrap, QLIKE corrections, MCS |
| `results/run_info_phase2.json` | Settings, package versions, Newey–West lags and the train/validation/test dates of every week |

In `forecasts_<ASSET>_<PERIOD>.csv.gz`, `time` is the start of the last observed bar (UTC), `y_h1`…`y_h4` are the realised targets at horizons of 1 to 4 bars, and `<model>_h<h>` are the forecasts, averaged over seeds for the networks.

## Names in the code and in the paper

| Code | Paper |
|---|---|
| `HAR-X12` | HAR-X |
| `HAR-D-TWK-R48` | HAR-D+ |
| `GRU-E-noSEAS`, `GRU-E-noCAL` | noSEAS, noCAL |
| `ENS-Mean (ds)` | pool with XGB-DS and XGB-DS-AV |
| `…_C` in the run name | hold-out, 1 Dec 2025 – 29 Nov 2026 |

`XGB-E` and `XGB-EAV` learn the raw target; `XGB-DS` and `XGB-DS-AV` learn the deseasonalised target.

## Full run

The notebooks were written for Google Colab and need a GPU for a full run. Run them in the order 01, 02, 03; each reads the cache of the previous one. On Colab, results go to `MyDrive/CryptoRV/`; change `DRIVE_DIR` (01, 02) or `RESULTS_DIR` and `DATA_DIR` (03) in the configuration cell to use another folder. Outside Colab the notebooks use the folder in the environment variable `RV_ROOT` (default `./rv_work`). On an A100, notebook 01 takes about 4 hours and notebook 02 about 2–2.5 hours. All notebooks save after each test week and can be resumed.

To test the code without network access or a GPU, set `RV_SMOKE=1`. The notebooks then run on a small synthetic dataset. The numbers from this mode have no meaning.

## Data

The raw data are not redistributed. The notebooks download them from:
- Binance public data, https://data.binance.vision (one-minute spot klines, checked against the published SHA-256 files);
- Crypto News Dataset (CryptoPanic headlines, CC0), https://github.com/soheilrahsaz/cryptoNewsDataset. The SHA-256 of the archive used in the paper is in `results/run_info_phase2.json` (`news_sha256`). A later version of the dataset may give slightly different news results.

## Notes for checking the paper

- **Significance counts in Table 2.** Holm's correction is applied within families of contrasts. The paper uses the families of notebooks 01 and 02 for the original contrasts and those of notebook 03 for contrasts added in review. The sheet `grades` in `phase2_summary.xlsx` puts 16 of the original contrasts into one larger family, which is stricter, so five counts are lower there; ENS-Mean → ENS-Stack at 2 hours is then significant in two runs instead of three.
- The forecasts of ENS-AdaState, one of the seven combination contrasts, were not saved. `original_families.py` therefore reports a lower and an upper case. In Table 2 this matters only for GRU-E → ENS-Mean at 2 hours (5/0 or 6/0; notebook 02 and the paper: 6/0).
- HAR-X vs GRU-E-cold and GRU-E-cold vs ENS-Mean were added after the first cold-start results were known.
- The switches `RUN_DELAY` and `RUN_SIM` in notebook 03 (news delays of 30 and 60 minutes, simulation with several paths) are off. These experiments were not run for the paper.
- VaR backtests, ENS-InvMSE, ENS-AdaState and ENS-Mean-Min are computed by the notebooks but not reported as results in the paper.
