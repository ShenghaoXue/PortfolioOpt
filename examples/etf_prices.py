"""Download one daily adjusted-close panel for a local experiment."""

import argparse
import hashlib
import io
import ssl
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio_opt as po

# Daily split- and dividend-adjusted Yahoo Finance closes, archived by manisahni.
REVISION = "2fb2b903b2f3f4414a8f98a0a2a6088293d21dfb"
DIGEST = "e94c9b4749a3cde54dc6c36b2d32813238bbe80b3b471a85845873e92fc0bf18"
URL = (
    f"https://api.github.com/repos/manisahni/marketdata/contents/daily_adjclose.csv?ref={REVISION}"
)
ASSET_CLASSES = {"SPY": "Equity", "EFA": "Equity", "IEF": "Bonds"}


def read_snapshot(content: bytes) -> pd.DataFrame:
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("adjusted-close snapshot failed its SHA-256 check")
    return pd.read_csv(io.BytesIO(content), index_col="Date", parse_dates=["Date"])


def prepare_prices(adjusted: pd.DataFrame) -> pd.DataFrame:
    """Select only adjusted closes, preserving gaps for input preparation."""
    if adjusted is None or adjusted.empty:
        raise ValueError("the provider returned no adjusted closes")
    if not isinstance(adjusted, pd.DataFrame) or not adjusted.columns.is_unique:
        raise ValueError("expected one adjusted close per ticker")
    if not isinstance(adjusted.index, pd.DatetimeIndex) or not adjusted.index.is_unique:
        raise ValueError("expected unique daily observations")
    result = adjusted.reindex(columns=list(ASSET_CLASSES)).sort_index().copy()
    result.index = result.index.tz_localize(None).normalize()
    result.index.name = "date"
    result.columns.name = None
    empty = result.columns[result.isna().all()]
    if len(empty):
        raise ValueError(f"missing adjusted closes for {list(empty)}")
    if not result.index.is_unique or np.isinf(result.to_numpy()).any() or (result <= 0).any().any():
        raise ValueError("expected positive, finite adjusted closes with one row per session")
    return result


def download(start: str, end: str, destination: Path) -> Path:
    """Verify the pinned snapshot and write the requested half-open date range."""
    import certifi

    if destination.exists():
        raise FileExistsError(f"choose a new price file or reuse {destination}")
    request = urllib.request.Request(URL, headers={"Accept": "application/vnd.github.raw+json"})
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        raw = read_snapshot(response.read())
    first, stop = pd.Timestamp(start), pd.Timestamp(end)
    if first < raw.index.min() or stop > raw.index.max() + pd.Timedelta(days=1):
        raise ValueError(
            f"requested range exceeds the snapshot ({raw.index.min().date()} to {raw.index.max().date()})"
        )
    closes = prepare_prices(raw.loc[(raw.index >= first) & (raw.index < stop)])
    destination.parent.mkdir(exist_ok=True, parents=True)
    closes.to_csv(destination, mode="x")
    return destination


def experiment(source: Path, name: str = "daily_etfs", output_dir: Path | str = "outputs"):
    return po.Experiment(
        name=name,
        prices=source,
        asset_classes=ASSET_CLASSES,
        pipelines=[
            po.Pipeline(
                "risk_budget",
                po.RiskParity(po.EqualBudget()),
                covariance=po.LedoitWolf(),
                constraints=po.Constraints(class_bounds={"Equity": {"lower": 0.2, "upper": 0.6}}),
            )
        ],
        training=po.Rolling(252),
        rebalance="monthly",
        rebalance_timing="next_period_start",
        buy_bps=2,
        sell_bps=2,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--prices", type=Path, default=Path("inputs/etfs.csv"))
    parser.add_argument(
        "--reuse", action="store_true", help="read the local CSV without downloading"
    )
    parser.add_argument("--name", default="daily_etfs")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if not args.reuse:
        download(args.start, args.end, args.prices)
    result = experiment(args.prices, args.name, args.output_dir).run()
    print(result.performance.to_string())
    print(result.manifest["exit_assumption"])
    print("Saved to", result.path)
