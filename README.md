# Portfolio optimization with Black–Litterman

**Aidin ABEDINI, Mohamed HAMICI, Laurent ANFERTE**

Academic project at Université Paris Dauphine–PSL and ENSAE Paris, June 2026. Historical evaluation revised 24 December 2026.

This study investigates Bayesian portfolio optimization with systematic momentum and macroeconomic views. Can macroeconomic information improve allocation beyond a momentum-only model?

[Research paper (PDF)](paper.pdf) · [Executed notebook](Portfolio_BlackLitterman.ipynb)

## Results

The main historical experiment runs from **2014-04-01 to 2026-01-02** (141 monthly holding periods), net of 10 bp per dollar traded.

| Portfolio | CAGR | Volatility | Sharpe | Max drawdown | Annual turnover |
|---|---:|---:|---:|---:|---:|
| Equal weight | 7.83% | 10.23% | 0.60 | -19.72% | 34.78% |
| Markowitz | 12.23% | 13.53% | 0.78 | -24.54% | 198.19% |
| BL Momentum | 9.77% | 12.72% | 0.64 | -20.49% | 531.13% |
| BL Ridge Momentum | 7.73% | 10.83% | 0.56 | -17.92% | 404.56% |
| BL Ridge Momentum + Macro | 6.01% | 11.16% | 0.40 | -20.83% | 573.47% |
| SPY | 13.51% | 15.41% | 0.78 | -23.79% | 8.51% |

**Finding:** adding macro factors did not improve the matched momentum-only Ridge allocation. The annualized arithmetic net-return increment was -1.58 percentage points (paired 95% block interval -3.13 to -0.41). The augmented model also had worse Sharpe and greater turnover. The conclusion is specific to this historical sample.

![Net wealth and monthly drawdown](results/performance.png)

[Metrics](results/metrics.csv) · [Cost sensitivity](results/cost_sensitivity.csv) · [Paired comparison](results/paired.json) · [Run manifest](results/run.json)

## Method

The fixed universe is SPY (US equities), EFA (developed ex-US equities), EEM (emerging equities), IEF (US Treasury bonds) and GLD (gold). All models use a 36-month covariance estimate, 20% diagonal shrinkage, an equal-weight reference prior, long-only fully invested weights and monthly rebalancing.

The two matched Ridge models use the same fitting procedure, validation windows, view uncertainty estimate and transaction costs. Their only difference is the feature set:

- **Ridge Momentum:** the five ETF momentum signals, excluding the latest month.
- **Ridge Momentum + Macro:** the same momentum signals plus changes in Treasury yield and VIX, CPI inflation and industrial production growth.

Return labels must have ended before each live and validation signal. Each macro observation is drawn from its ALFRED vintage on the prior calendar day. Price history begins in January 2010; macro vintages begin in November 2010 because the VIX archive has no earlier vintages. The terminal signal is not traded.

See the paper and notebook for formulas, specification, benchmarks, transaction-cost sensitivity and limitations.

## Reproduce

Python 3.12:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m notebook Portfolio_BlackLitterman.ipynb
```

Open the notebook from the repository root and run all cells. The default experiment downloads adjusted daily closing prices and point-in-time ALFRED graph CSV vintages without an API key. The first run may take several minutes; later runs reuse the local cache. An optional `FRED_API_KEY` environment variable selects the FRED real-time observations API instead. No later revisions are substituted for historical vintages. Invalid or missing inputs fail explicitly.

`RUN_MODE=price_only` excludes the macro-augmented model and is only a diagnostic. The published results are the main macro experiment.

## Data and limitations

- [Yahoo Finance](https://finance.yahoo.com/): adjusted daily ETF closes, 2010-01-01 to 2026-01-15, inclusive. These are as-downloaded adjusted prices, not historical price vintages.
- [ALFRED](https://alfred.stlouisfed.org/): historical vintages of [GS10](https://alfred.stlouisfed.org/series?seid=GS10), [VIXCLS](https://alfred.stlouisfed.org/series?seid=VIXCLS), [CPIAUCSL](https://alfred.stlouisfed.org/series?seid=CPIAUCSL), [INDPRO](https://alfred.stlouisfed.org/series?seid=INDPRO). Original data sources: Federal Reserve Board, Cboe, and US Bureau of Labor Statistics.

For an independent algebraic check of the cached historical run, execute `python -m tests.verify_historical`. No raw third-party data or credentials are distributed. The run manifest records versions, data and source fingerprints; revised source prices can change a future download. Universe selection is retrospective. Results use monthly endpoints, approximate fixed trading costs, zero taxes, and no market impact. The comparison is historical and educational, not investment advice.

## References

Black, F., & Litterman, R. (1992). [Global Portfolio Optimization](https://doi.org/10.2469/faj.v48.n5.28). *Financial Analysts Journal*, 48(5), 28–43.

Hoerl, A. E., & Kennard, R. W. (1970). [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://doi.org/10.1080/00401706.1970.10488634). *Technometrics*, 12(1), 55–67.
