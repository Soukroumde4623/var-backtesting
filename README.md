# VaR and Expected Shortfall backtesting

Six market risk models forecast daily VaR and Expected Shortfall on the S&P 500, 1994 to 2022, then
face the tests a model validation team would run. **Every model underestimates the risk.**

![Results](results/var_backtest.png)

99% VaR, 7,300 days, about 73 exceptions expected:

| Model | Exceptions | Kupiec p | Independence p | ES test p |
|---|---|---|---|---|
| Historical 250d | 128 | < 0.001 | < 0.001 | < 0.001 |
| Normal 250d | 188 | < 0.001 | < 0.001 | < 0.001 |
| EWMA 0.94 | 165 | < 0.001 | 0.017 | < 0.001 |
| GARCH(1,1)-t | 100 | 0.003 | 0.015 | 0.001 |
| Filtered HS | 91 | 0.041 | 0.140 | 0.021 |

- Only filtered historical simulation passes the VaR tests at 97.5%; it is still rejected at 99%.
- Kupiec, Christoffersen, Basel and Du-Escanciano tests, each checked against a reference.
- Limits: one index, a symmetric GARCH, and estimation error ignored by the tests.

```bash
pip install -e ".[dev]"
pytest
varbt --out results
```

Data: S&P 500 closes from [skfolio](https://github.com/skfolio/skfolio) (BSD 3-Clause), downloaded
on first run.
