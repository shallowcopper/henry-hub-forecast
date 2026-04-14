import os
import numpy as np
import pandas as pd
import requests

EIA_API_KEY = os.getenv("EIA_API_KEY", "")

# ── 1. Fetch ────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    print("Fetching Henry Hub data...")
    try:
        if EIA_API_KEY:
            df = fetch_eia_api()
        else:
            print("No API key — using synthetic data")
            df = synthetic_data()
    except Exception as e:
        print(f"Fetch failed ({e}) — using synthetic data")
        df = synthetic_data()

    # Reindex to full calendar, forward-fill weekends/holidays
    full_idx        = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df              = df.reindex(full_idx)
    df["is_filled"] = df["price"].isna().astype(int)
    df["price"]     = df["price"].ffill()
    df.index.name   = "date"

    print(f"  ✓ {len(df):,} rows  ({df.index.min().date()} → {df.index.max().date()})")
    return df


def fetch_eia_api() -> pd.DataFrame:
    url = (
        "https://api.eia.gov/v2/natural-gas/pri/sum/data/"
        f"?api_key={EIA_API_KEY}"
        "&frequency=daily&data[0]=value"
        "&facets[duoarea][]=Y35NY&facets[product][]=EPG0"
        "&sort[0][column]=period&sort[0][direction]=asc&length=5000"
    )
    rows, offset = [], 0
    while True:
        r = requests.get(url + f"&offset={offset}", timeout=30)
        r.raise_for_status()
        data = r.json()["response"]["data"]
        if not data: break
        rows.extend(data)
        offset += 5000
        if len(data) < 5000: break

    df = pd.DataFrame(rows)[["period","value"]].rename(
        columns={"period":"date","value":"price"})
    df["date"]  = pd.to_datetime(df["date"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.sort_values("date").set_index("date")


def synthetic_data() -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.date_range("1997-01-07", "2021-12-31", freq="B")
    n     = len(dates)
    t     = np.linspace(0, 1, n)
    trend    = 4.5 * np.exp(-0.5 * t) + 2.0 * t
    seasonal = 0.8 * np.sin(2 * np.pi * t * 25)
    noise    = np.random.normal(0, 0.25, n)
    spikes   = np.zeros(n)
    for idx in [500, 1200, 1800, 2800]:
        spikes[idx] = np.random.uniform(4, 10)
    price = np.maximum(0.5, trend + seasonal + noise + spikes)
    return pd.DataFrame({"price": price}, index=dates)


# ── 2. EDA ──────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame) -> None:
    p        = df["price"]
    mu, sig  = p.mean(), p.std()
    outliers = df[abs(p - mu) > 3 * sig]

    print("\n── EDA ──────────────────────────────────────────────")
    print(f"  Rows         : {len(df):,}")
    print(f"  Forward-fills: {df['is_filled'].sum():,}  ({df['is_filled'].mean():.1%})")
    print(f"  Price range  : ${p.min():.2f} – ${p.max():.2f}")
    print(f"  Mean / Median: ${mu:.2f} / ${p.median():.2f}")
    print(f"  Std dev      : ${sig:.2f}")
    print(f"  Outliers (3 Sigma): {len(outliers):,}")
    print(f"  Null prices  : {p.isna().sum()}")
    print(f"\n  Monthly averages:")
    monthly = df.groupby(df.index.month)["price"].mean()
    months  = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]
    for m, avg in zip(months, monthly):
        bar = "█" * int(avg * 3)
        print(f"    {m}  {bar}  ${avg:.2f}")
    print("─────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    df = load_data()
    run_eda(df)
    df.to_csv("data_stage1.csv")
    print("Saved -> data_stage1.csv")