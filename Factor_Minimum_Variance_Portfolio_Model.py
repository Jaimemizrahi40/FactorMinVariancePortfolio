from AlgorithmImports import *
import numpy as np
from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize, LinearConstraint, Bounds
from datetime import datetime, timedelta


class FactorMinVariance(QCAlgorithm):
    """
    Long-only min variance on 40 large-cap stocks.
    Sigma = B Sigma_f B' + Ledoit-Wolf residual covariance (factors: SPY, BND), plus ridge.
    Constraints: sum(w)=1, 0 <= w <= max_weight, |B'w| <= factor caps.
    """

    def initialize(self):
        self.set_start_date(2018, 1, 1)
        self.set_cash(100000)
        self.settings.free_portfolio_value_percentage = 0
        self.settings.minimum_order_margin_portfolio_percentage = 0
        self.universe_settings.resolution = Resolution.DAILY

        self.max_weight = float(self.get_parameter("max_weight", "0.10"))   # 0.10 or 0.05

        asset_tickers = [
            "AAPL", "MSFT", "GOOG", "NVDA", "INTC", "CSCO",
            "VZ", "T", "DIS",
            "AMZN", "HD", "MCD", "NKE",
            "PG", "KO", "PEP", "WMT", "COST",
            "JNJ", "PFE", "MRK", "UNH", "ABT",
            "JPM", "BAC", "WFC", "V",
            "CAT", "HON", "UNP", "UPS", "LMT",
            "XOM", "CVX", "COP",
            "NEE", "DUK", "SO",
            "APD", "AMT",
        ]
        self.asset_symbols = [self.add_equity(t, Resolution.DAILY).symbol for t in asset_tickers]
        self.factor_symbols = [self.add_equity(t, Resolution.DAILY).symbol for t in ["SPY", "BND"]]

        self.lookback = 252
        self.rebalance_interval = timedelta(days=90)    # calendar days
        self.last_rebalance = datetime.min
        self.ridge = 1e-3                                # fraction of average variance
        self.factor_caps = np.array([1.0, 2.0])          # cap on |B^T w| for SPY, BND

        # Diagnostics state
        self.prev = None                                 # (assets, weights, predicted vol)
        self.ratios = []
        self.fail_count = 0
        self.fail_streak = 0
        self.skip_count = 0
        self.solver_use = {"slsqp": 0, "trust-constr": 0}
        self.prev_px, self.prev_qty = {}, {}
        self.windows = {"covid_2020": (datetime(2020, 2, 19), datetime(2020, 3, 23)),
                        "y2022": (datetime(2022, 1, 1), datetime(2022, 12, 31))}
        self.attrib = {k: {} for k in self.windows}
        self.schedule.on(self.date_rules.every_day("SPY"),
                         self.time_rules.before_market_close("SPY", 1),
                         self.track_pnl)

        self.debug(f"RUN factor max_weight={self.max_weight}")

    @staticmethod
    def exposure_range(b, ub):
        """Min and max achievable sum(w*b) with 0 <= w <= ub, sum(w) = 1."""
        s = np.sort(b)
        n_full = int(1 / ub + 1e-9)
        rem = 1 - n_full * ub
        extra = rem > 1e-9 and n_full < len(s)
        lo = ub * s[:n_full].sum() + (rem * s[n_full] if extra else 0.0)
        hi = ub * s[::-1][:n_full].sum() + (rem * s[::-1][n_full] if extra else 0.0)
        return lo, hi

    def solve(self, S, B, N):
        """Long-only min variance with box and factor-exposure constraints."""
        K = B.shape[1]
        C = self.factor_caps[:K]
        ub = self.max_weight
        Sn = S / np.mean(np.diag(S))                     # normalize: objective ~ O(1)
        w0 = np.ones(N) / N
        f = lambda w: w @ Sn @ w
        g = lambda w: 2 * Sn @ w

        cons = [{"type": "eq",   "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(N)},
                {"type": "ineq", "fun": lambda w: C - B.T @ w, "jac": lambda w: -B.T},
                {"type": "ineq", "fun": lambda w: C + B.T @ w, "jac": lambda w: B.T}]
        res = minimize(f, w0, jac=g, bounds=[(0, ub)] * N, constraints=cons,
                       method="SLSQP", options={"ftol": 1e-10, "maxiter": 1000})
        if res.success:
            return res.x, "slsqp"
        msg1 = res.message

        lin = [LinearConstraint(np.ones((1, N)), 1, 1), LinearConstraint(B.T, -C, C)]
        res2 = minimize(f, w0, jac=g, hess=lambda w: 2 * Sn, method="trust-constr",
                        bounds=Bounds(0, ub), constraints=lin,
                        options={"maxiter": 1000, "gtol": 1e-10, "xtol": 1e-10})
        x = res2.x
        if res2.success and x.min() > -1e-6 and abs(x.sum() - 1) < 1e-6:
            return x, "trust-constr"

        if self.fail_streak == 0:                        # log only the first failure of a streak
            rng = [tuple(np.round(self.exposure_range(B[:, k], ub), 2)) for k in range(K)]
            self.debug(f"{self.time:%Y-%m-%d} optimizer failed | slsqp: {msg1} | "
                       f"trust-constr: {res2.message} | achievable exposure ranges {rng} "
                       f"vs caps {C.tolist()}")
        return None, "failed"

    def on_data(self, data: Slice):
        if self.time - self.last_rebalance < self.rebalance_interval:
            return

        symbols = self.asset_symbols + self.factor_symbols
        history = self.history(symbols, self.lookback, Resolution.DAILY)
        if history.empty:
            return

        prices = history.close.unstack(level=0).dropna(axis=1, how="any")
        returns = prices.pct_change().dropna()
        assets = [s for s in self.asset_symbols if s in returns.columns]
        factors = [s for s in self.factor_symbols if s in returns.columns]
        if len(returns) < 100 or len(factors) < 2 or len(assets) < 5:
            self.skip_count += 1
            return

        Y = returns[assets].to_numpy()
        F = returns[factors].to_numpy()
        T, N = Y.shape

        # Betas and residuals (OLS)
        X = np.column_stack([np.ones(T), F])
        coef = np.linalg.lstsq(X, Y, rcond=None)[0]
        B = coef[1:].T                                   # N x K
        resid = Y - X @ coef
        rc = np.corrcoef(resid.T)
        rcorr = float(np.abs(rc[~np.eye(N, dtype=bool)]).mean())

        # Factor covariance: LW on standardized factors, then rescale
        sd = F.std(axis=0, ddof=1)
        Sigma_f = LedoitWolf().fit(F / sd).covariance_ * np.outer(sd, sd)

        # Total covariance: systematic + Ledoit-Wolf residual covariance, plus ridge
        Sigma = B @ Sigma_f @ B.T + LedoitWolf().fit(resid).covariance_
        Sigma = Sigma + self.ridge * np.trace(Sigma) / N * np.eye(N)
        S = Sigma * 252 * 1e4                            # annualized, in %^2

        w, how = self.solve(S, B, N)
        if w is None:
            self.fail_count += 1
            self.fail_streak += 1
            return
        w = np.clip(np.where(w < 1e-4, 0.0, w), 0.0, self.max_weight)
        w = w / w.sum()
        self.fail_streak = 0
        self.solver_use[how] += 1

        # Diagnostic: realized vs predicted vol of the PREVIOUS portfolio
        if self.prev is not None:
            p_assets, p_w, p_vol = self.prev
            since = returns.loc[returns.index > self.last_rebalance]
            if len(since) > 20 and all(a in since.columns for a in p_assets):
                real = float((since[p_assets].to_numpy() @ p_w).std(ddof=1) * np.sqrt(252))
                self.ratios.append(real / p_vol)
                self.debug(f"{self.time:%Y-%m-%d} pred_vol={p_vol:.3f} "
                           f"real_vol={real:.3f} ratio={real / p_vol:.2f}")

        w0 = np.ones(N) / N
        pred = float(np.sqrt(w @ S @ w) / 100)
        ew_vol = float(np.sqrt(w0 @ S @ w0) / 100)
        n_cap = int((w > self.max_weight - 1e-4).sum())
        free = 1 - n_cap * self.max_weight
        top = sorted(zip([s.value for s in assets], w), key=lambda x: -x[1])[:6]
        self.debug(f"{self.time:%Y-%m-%d} {how} vol={pred:.3f} ew_vol={ew_vol:.3f} "
                   f"at_cap={n_cap} free={free:.2f} nonzero={int((w > 1e-4).sum())} "
                   f"rcorr={rcorr:.2f} Bw={np.round(B.T @ w, 2).tolist()} "
                   f"top={[(t, round(float(x), 3)) for t, x in top]}")
        self.prev = (assets, w, pred)

        self.set_holdings([PortfolioTarget(s, float(w[i])) for i, s in enumerate(assets)])
        self.last_rebalance = self.time

    def track_pnl(self):
        """Daily P&L per asset = prior-day quantity x price change, accumulated in each window."""
        d = self.time.replace(tzinfo=None)
        for name, (a, b) in self.windows.items():
            if a <= d <= b:
                for s in self.asset_symbols:
                    if s in self.prev_px:
                        pnl = self.prev_qty[s] * (self.securities[s].price - self.prev_px[s])
                        self.attrib[name][s.value] = self.attrib[name].get(s.value, 0.0) + pnl
        for s in self.asset_symbols:
            self.prev_px[s] = self.securities[s].price
            self.prev_qty[s] = self.portfolio[s].quantity

    def on_end_of_algorithm(self):
        self.debug(f"END factor max_weight={self.max_weight} "
                   f"failures={self.fail_count} skipped={self.skip_count} solver_use={self.solver_use}")
        if self.ratios:
            self.debug(f"realized/predicted vol: mean={np.mean(self.ratios):.2f} "
                       f"median={np.median(self.ratios):.2f} "
                       f"min={min(self.ratios):.2f} max={max(self.ratios):.2f}")
        for name, d in self.attrib.items():
            worst = sorted(d.items(), key=lambda kv: kv[1])[:8]
            self.debug(f"{name} total P&L={sum(d.values()):,.0f} | worst: " +
                       ", ".join(f"{k} {v:,.0f}" for k, v in worst))
