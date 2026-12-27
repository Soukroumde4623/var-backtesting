"""Backtest six VaR and ES models on the S&P 500: `varbt --out results`."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from . import backtests as bt
from . import models
from .data import load_returns

START, END = "1994-01-01", "2022-12-31"

COLORS = {
    "Historical 250d": "#dc2626",
    "Historical 500d": "#f97316",
    "Normal 250d": "#a855f7",
    "EWMA 0.94": "#0ea5e9",
    "GARCH(1,1)-t": "#64748b",
    "Filtered HS": "#16a34a",
}


def forecasts(returns: pd.Series) -> tuple[dict[str, models.Forecast], pd.DataFrame]:
    """All models, cut to the common evaluation period."""

    fhs, garch, params = models.filtered_and_garch(returns, window=1000, refit=20)

    out = {
        "Historical 250d": models.historical(returns, 250),
        "Historical 500d": models.historical(returns, 500),
        "Normal 250d": models.gaussian(returns, 250),
        "EWMA 0.94": models.ewma(returns, 0.94),
        "GARCH(1,1)-t": garch,
        "Filtered HS": fhs,
    }

    return {k: f.between(START, END) for k, f in out.items()}, params


def backtest_table(returns: pd.Series, fc: dict[str, models.Forecast]) -> pd.DataFrame:
    rows = []

    for name, f in fc.items():
        r = returns.loc[f.var.index]

        for alpha in models.LEVELS:
            hits = (r < -f.var[alpha]).to_numpy()
            c = bt.christoffersen(hits, alpha)
            es = bt.es_test(f.pit.to_numpy(), alpha)

            rows.append(
                {
                    "model": name,
                    "level": f"{1 - alpha:.1%}",
                    "days": len(hits),
                    "exceptions": int(hits.sum()),
                    "expected": round(alpha * len(hits), 1),
                    "rate_pct": round(100 * hits.mean(), 2),
                    "kupiec_p": round(bt.kupiec(hits, alpha).pvalue, 3),
                    "independence_p": round(c.independence.pvalue, 3),
                    "coverage_p": round(c.conditional_coverage.pvalue, 3),
                    "es_z": round(es.statistic, 2),
                    "es_p": round(es.pvalue, 3),
                    "mean_var_pct": round(100 * f.var[alpha].mean(), 2),
                    "mean_es_pct": round(100 * f.es[alpha].mean(), 2),
                }
            )

    return pd.DataFrame(rows)


def traffic_table(returns: pd.Series, fc: dict[str, models.Forecast]) -> pd.DataFrame:
    """Basel zones of every 250-day window, for the 99% VaR."""

    rows = []

    for name, f in fc.items():
        hits = returns.loc[f.var.index] < -f.var[0.01]
        counts = bt.rolling_exceptions(hits)
        zones = counts.astype(int).map(bt.traffic_light)

        rows.append(
            {
                "model": name,
                "green_pct": round(100 * (zones == "green").mean(), 1),
                "yellow_pct": round(100 * (zones == "yellow").mean(), 1),
                "red_pct": round(100 * (zones == "red").mean(), 1),
                "worst_250d": int(counts.max()),
                "exceptions_2008": int(hits.loc["2008"].sum()),
                "exceptions_2020": int(hits.loc["2020"].sum()),
            }
        )

    return pd.DataFrame(rows)


def plot(returns: pd.Series, fc: dict[str, models.Forecast], path: Path) -> None:
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(12, 8.2), constrained_layout=True, height_ratios=[1.1, 1]
    )

    # Top: the 2008 crisis, day by day.
    window = slice("2007-06-01", "2009-12-31")
    r = 100 * returns.loc[window]
    top.bar(r.index, r, width=1.5, color="#cbd5e1", label="S&P 500 daily return")

    for name in ["Historical 250d", "Filtered HS"]:
        v = -100 * fc[name].var[0.01].loc[window]
        hits = r < v

        top.plot(v.index, v, color=COLORS[name], lw=1.3, label=f"99% VaR, {name}")
        top.scatter(
            r.index[hits], r[hits], color=COLORS[name], s=16, zorder=3, label=None
        )

    top.set_ylabel("Daily return (%)")
    top.set_title(
        "2007 to 2009: historical VaR moves too late and stays high for a year, "
        "filtered HS tracks volatility",
        loc="left",
    )
    top.legend(loc="lower left", frameon=False)

    # Bottom: the supervisor's view, exceptions over the last 250 days.
    bottom.axhspan(0, 4.5, color="#dcfce7")
    bottom.axhspan(4.5, 9.5, color="#fef9c3")
    bottom.axhspan(9.5, 30, color="#fee2e2")

    for name in ["Historical 250d", "EWMA 0.94", "GARCH(1,1)-t", "Filtered HS"]:
        hits = returns.loc[fc[name].var.index] < -fc[name].var[0.01]
        bottom.plot(bt.rolling_exceptions(hits), color=COLORS[name], lw=1.2, label=name)

    bottom.set_ylim(0, 17)
    bottom.set_ylabel("99% VaR exceptions, last 250 days")
    bottom.set_title(
        "Basel traffic light: green up to 4 exceptions, red from 10", loc="left"
    )
    bottom.legend(loc="upper left", frameon=False, ncol=4)

    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=150)
    plt.close(fig)

    # A 32-colour palette looks the same and makes the file five times smaller.
    image = Image.open(buffer).convert("RGB")
    image.quantize(colors=32, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results", help="folder for tables and chart")
    parser.add_argument("--data", default="data", help="cache for the downloaded file")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    returns = load_returns(args.data)
    fc, params = forecasts(returns)

    table = backtest_table(returns, fc)
    traffic = traffic_table(returns, fc)

    table.to_csv(out / "backtests.csv", index=False)
    traffic.to_csv(out / "traffic_light.csv", index=False)
    params.to_csv(out / "garch_parameters.csv", float_format="%.6g")
    plot(returns, fc, out / "var_backtest.png")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
        print()
        print(traffic.to_string(index=False))
        print()
        print("GARCH fits:", len(params), "| median parameters:")
        print(params.median().to_string(float_format="{:.4g}".format))

    index = next(iter(fc.values())).pit.index
    print(
        f"\nEvaluation: {index[0]:%Y-%m-%d} to {index[-1]:%Y-%m-%d}, {len(index)} days"
    )


if __name__ == "__main__":
    main()
