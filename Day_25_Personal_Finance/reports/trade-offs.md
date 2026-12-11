# Trade-offs report

| Choice | Benefit | Limitation |
|---|---|---|
| NumPy + pandas | Fast, readable vectorized processing | In-memory; RAM grows with data |
| Synthetic transactions | Safe and repeatable tests | Not representative of real users |
| TOML settings | Simple external configuration | Requires a local settings file |
| Single-process CLI | Easy one-command run | No scheduling, database or web UI |
| Float amounts | Simple numeric demonstration | Production finance should use integer minor units or Decimal to avoid rounding issues |
