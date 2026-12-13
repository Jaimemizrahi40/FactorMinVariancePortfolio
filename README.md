# Factor-Constrained Minimum-Variance Portfolio Optimization

A quantitative portfolio optimization strategy implemented in **Python using QuantConnect's LEAN framework**. The project constructs a long-only portfolio of 40 large-cap US equities, minimizing estimated portfolio variance while controlling systematic exposure to equity and bond market factors.

The methodology combines multi-factor regression, Ledoit-Wolf covariance shrinkage, and constrained quadratic optimization to construct portfolios with an emphasis on risk management and diversification.

## Overview

Traditional minimum-variance optimization relies on estimating the covariance matrix of asset returns. However, covariance estimates can be noisy, particularly when estimating relationships across a relatively large universe of securities using limited historical observations.

This project addresses that challenge through a factor-based covariance model. Stock returns are decomposed into systematic factor exposures and residual returns, allowing systematic and idiosyncratic risk to be modeled separately.

**Key Features:**
- 40 large-cap US equities across multiple sectors.
- Two-factor regression model using SPY and BND.
- Ordinary Least Squares (OLS) estimation of factor loadings.
- Ledoit-Wolf shrinkage for factor and residual covariance estimation.
- Ridge regularization for improved numerical conditioning.
- Long-only minimum-variance portfolio optimization.
- Individual position limits and aggregate factor-exposure constraints.
- SLSQP optimization with a `trust-constr` fallback.
- Periodic portfolio rebalancing and risk diagnostics.
- Historical P&L attribution during the 2020 COVID-19 market crash and 2022 bear market.

## Methodology

### 1. Investment Universe and Historical Data

The strategy considers 40 large-cap US equities spanning technology, consumer goods, healthcare, financials, industrials, energy, and utilities.

SPY and BND are included as explanatory factors rather than portfolio constituents.

**Configuration:**
- Historical lookback: 252 daily observations.
- Rebalancing frequency: 90 calendar days.
- Initial capital: $100,000.
- Default maximum individual allocation: 10%.

Historical closing prices are converted into daily percentage returns:

$$
R_t = \frac{P_t-P_{t-1}}{P_{t-1}}
$$

### 2. Factor Regression

Individual stock returns are modeled using a two-factor linear regression:

$$
R_i = \alpha_i + \beta_{i,1}F_1 + \beta_{i,2}F_2 + \epsilon_i
$$

Where:
- $R_i$ represents the return of stock $i$.
- $F_1$ represents SPY returns.
- $F_2$ represents BND returns.
- $\beta_{i,1}$ and $\beta_{i,2}$ represent factor sensitivities.
- $\epsilon_i$ represents unexplained residual returns.

Factor loadings are estimated using Ordinary Least Squares (OLS):

$$
\hat{\Theta} = (X^TX)^{-1}X^TY
$$

The implementation uses NumPy's numerically stable least-squares solver.

The resulting factor loading matrix is:

$$
B \in \mathbb{R}^{40 \times 2}
$$

Residual returns are calculated by subtracting the fitted factor model from observed stock returns.

### 3. Covariance Estimation

The total covariance matrix is constructed using a factor-based decomposition:

$$
\boxed{\Sigma = B\Sigma_fB^T+\Sigma_\epsilon}
$$

Where:
- $B$ is the matrix of estimated factor loadings.
- $\Sigma_f$ is the covariance matrix of the systematic factors.
- $\Sigma_\epsilon$ is the residual covariance matrix.

Both covariance components are estimated using **Ledoit-Wolf shrinkage**.

The shrinkage estimator combines the sample covariance matrix with a structured target:

$$
\Sigma_{LW} = (1-\delta)S+\delta F
$$

This reduces estimation noise and improves the stability of covariance estimates used in portfolio optimization.

A ridge adjustment is subsequently applied:

$$
\Sigma_{\text{adjusted}} =
\Sigma+\lambda\frac{\operatorname{tr}(\Sigma)}{N}I
$$

Where $\lambda=0.001$.

Finally, covariance estimates are annualized using 252 trading days.

### 4. Portfolio Optimization

The strategy solves a constrained minimum-variance optimization problem:

$$
\boxed{\min_w \quad w^T\Sigma w}
$$

Subject to:

**Fully invested portfolio**

$$
\sum_{i=1}^{N}w_i=1
$$

**Long-only allocation and position limits**

$$
0\leq w_i\leq w_{\max}
$$

**Aggregate factor-exposure constraints**

$$
|B^Tw|\leq
\begin{bmatrix}
1\\
2
\end{bmatrix}
$$

The factor constraints limit aggregate portfolio sensitivity to SPY and BND, respectively.

The optimization is implemented using SciPy's SLSQP solver, with `trust-constr` as a fallback when the primary solver fails.

The default maximum position weight is 10%, configurable through the QuantConnect parameter `max_weight`. A 5% maximum can also be specified.

### 5. Rebalancing and Risk Diagnostics

The portfolio is rebalanced every 90 calendar days using the latest available historical observations.

The algorithm records several diagnostics:

| Metric | Purpose |
|---|---|
| Predicted volatility | Estimates annualized portfolio risk |
| Equal-weight volatility | Provides a portfolio benchmark |
| Realized volatility | Measures subsequent portfolio risk |
| Predicted/realized volatility ratio | Evaluates covariance-model calibration |
| Residual correlation | Measures remaining pairwise dependence |
| Factor exposures | Monitors systematic portfolio risk |
| Position concentration | Tracks allocations at maximum weight |
| Solver failures | Monitors optimization reliability |

The predicted-versus-realized volatility comparison evaluates the quality of the covariance estimation process.

$$
Q=\frac{\sigma_{\text{realized}}}{\sigma_{\text{predicted}}}
$$

A ratio near 1 indicates that realized volatility is close to the model's prediction.

### 6. Historical P&L Attribution

The implementation also tracks asset-level dollar P&L during two historical market periods:

- February–March 2020: COVID-19 market crash.
- Calendar year 2022: Bear market and rising interest rates.

Daily asset-level P&L is calculated as:

$$
P\&L_{i,t}=q_{i,t-1}(P_{i,t}-P_{i,t-1})
$$

At the end of the backtest, the algorithm identifies the largest negative contributors during each period.

This provides an additional perspective on portfolio behavior during periods of significant market stress.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation |
| QuantConnect LEAN | Algorithmic trading and backtesting |
| NumPy | Numerical computing and matrix operations |
| SciPy | Constrained numerical optimization |
| scikit-learn | Ledoit-Wolf covariance estimation |
| OLS Regression | Factor loading estimation |

## Running the Algorithm

The strategy is designed to run within the QuantConnect LEAN environment.

1. Create a Python algorithm project in QuantConnect.
2. Add the strategy implementation.
3. Configure the `max_weight` parameter if desired.
4. Run the backtest and inspect the algorithm logs.

**Example parameter configurations:**

| Parameter | Value |
|---|---:|
| `max_weight` | 0.10 |
| Alternative `max_weight` | 0.05 |

The default configuration uses a 10% maximum allocation per stock.

## Research Considerations and Limitations

Several considerations are important when interpreting the results:

- **Covariance estimation:** Historical covariance estimates may not fully capture changing market relationships or extreme market conditions.
- **Factor specification:** SPY and BND capture broad equity and bond exposures but do not represent every systematic risk factor.
- **Universe selection:** The strategy uses a predefined universe rather than a historically reconstructed constituent universe, which introduces potential survivorship bias.
- **Transaction costs:** Execution costs, slippage, and market impact must be considered when evaluating implementable performance.
- **Rebalancing:** Periodic optimization introduces sensitivity to the selected lookback window and rebalancing frequency.

The project emphasizes covariance estimation, portfolio construction, and risk diagnostics rather than return forecasting.

## Project Objective

The objective is to explore how statistical estimation and numerical optimization can be combined to construct diversified portfolios under explicit risk constraints.

By integrating factor modeling, covariance shrinkage, and constrained optimization, the project provides a framework for investigating portfolio risk, systematic exposure, and the stability of minimum-variance allocations.

---

**Core Areas:** Quantitative Finance · Portfolio Optimization · Factor Models · Statistical Estimation · Covariance Shrinkage · Numerical Optimization · Algorithmic Trading
