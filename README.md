# Factor-Based Minimum Variance Portfolio Algorithm

This project implements a **factor-based, long-only minimum variance portfolio** strategy using [QuantConnect](https://www.quantconnect.com/)’s Lean framework. The algorithm trades ETFs while controlling for factor exposures and applying modern covariance estimation techniques.  

---

## Overview

The algorithm aims to construct a **long-only portfolio of 4 ETFs** while minimizing portfolio variance, based on factor exposures derived from market proxies (SPY and BND). Key features include:

- **Factor-based approach**: Uses SPY (equity market) and BND (bond market) as factors.
- **Covariance estimation**: Employs **Ledoit-Wolf shrinkage** for factor covariance and separates idiosyncratic variance.
- **Rebalancing**: Portfolio is rebalanced approximately every 100 days using a 1-year lookback of daily data.
- **Long-only constraints**: Ensures all asset weights are non-negative and sum to 100%.

### Traded ETFs

- `TLT` – iShares 20+ Year Treasury Bond ETF  
- `GLD` – SPDR Gold Shares  
- `XLE` – Energy Select Sector SPDR Fund  
- `QQQ` – Invesco QQQ Trust  

### Factor Proxies (not traded)

- `SPY` – S&P 500 ETF  
- `BND` – Vanguard Total Bond Market ETF  

---

## How It Works

1. **Historical data fetching**: Collect daily prices for traded assets and factors over a 1-year lookback.  
2. **Return calculation**: Compute daily returns for assets and factors.  
3. **Factor exposure estimation**: Estimate factor betas (B matrix) using ordinary least squares (OLS).  
4. **Covariance estimation**:
   - Factor covariance via **Ledoit-Wolf shrinkage**.
   - Idiosyncratic variance computed from residuals of OLS regression.  
5. **Total covariance**: Sum of factor-driven and idiosyncratic variance matrices, plus a small ridge for numerical stability.  
6. **Portfolio optimization**: Compute **long-only minimum variance weights** using the closed-form solution.  
7. **Trade execution**: Adjust portfolio holdings according to the optimized weights.  
8. **Diagnostics**: Logs include asset volatilities, factor exposures, and post-trade holdings.  

---

## Parameters

| Parameter | Description |
|-----------|-------------|
| `lookback` | Number of trading days to use for historical data (default: 252) |
| `rebalance_interval` | Time between portfolio rebalances (default: 100 days) |
| `epsilon` | Small ridge added to covariance for numerical stability (default: 1e-6) |
| `factor_exposure_limit` | Placeholder for future factor exposure constraints (currently not enforced) |

---

## Requirements

- [QuantConnect Lean](https://www.quantconnect.com/lean)  
- Python 3.8+  
- `numpy`, `pandas`, `scikit-learn`  

---

## Usage

1. Clone this repository or copy the script into your QuantConnect project.  
2. Configure algorithm settings (start date, cash, tickers, lookback, etc.) as needed.  
3. Run in the **QuantConnect backtester** or **live trading environment**.  

Example:

```python
algo = FactorMinVariancePortfolio()
algo.initialize()
