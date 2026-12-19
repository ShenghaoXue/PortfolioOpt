"""Read only the monthly, value-weighted section of Ken French's public archive."""

import hashlib
import io
import re
import ssl
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "industries.zip"
DATA_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_CSV.zip"
)


def parse_monthly(archive: bytes) -> pd.DataFrame:
    """Return aligned decimal returns and reject missing months or sentinel values."""
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        files = [f for f in z.infolist() if f.filename.lower().endswith(".csv")]
        if len(files) != 1 or files[0].file_size > 10_000_000:
            raise ValueError("unexpected industry archive format")
        lines = z.read(files[0]).decode("latin-1").splitlines()
    header = "Average Value Weighted Returns -- Monthly"
    start = next((i + 1 for i, row in enumerate(lines) if row.strip() == header), None)
    if start is None:
        raise ValueError("monthly value-weighted table missing")
    rows = [lines[start]]
    for line in lines[start + 1 :]:
        if not re.match(r"^\s*\d{6},", line):
            break
        rows.append(line)
    frame = pd.read_csv(io.StringIO("\n".join(rows)), index_col=0, na_values=[-99.99, -999])
    frame.columns = frame.columns.str.strip()
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    frame.index.name = "month"
    expected = pd.period_range("1999-12", "2025-12", freq="M")
    frame = frame.loc["1999-12":"2025-12"]
    if (
        frame.shape[1] != 10
        or not frame.index.to_period("M").equals(expected)
        or frame.isna().any().any()
    ):
        raise ValueError("expected ten complete monthly series from 1999-12 through 2025-12")
    return frame / 100.0


def industry_returns(*, refresh: bool = False) -> pd.DataFrame:
    """Cache the provider's archive locally. The data must stay out of source control."""
    if refresh or not CACHE.exists():
        import certifi

        context = ssl.create_default_context()
        context.load_verify_locations(certifi.where())
        with urllib.request.urlopen(DATA_URL, timeout=60, context=context) as response:
            archive = response.read(5_000_001)
        if len(archive) > 5_000_000:
            raise ValueError("unexpected archive size")
        data = parse_monthly(archive)
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(archive)
        return data
    return parse_monthly(CACHE.read_bytes())


def fingerprint(data: pd.DataFrame) -> str:
    """Identify the exact data slice even if newer months are added to the archive."""
    normalized = data.to_csv(float_format="%.6f", date_format="%Y%m", lineterminator="\n")
    return hashlib.sha256(normalized.encode()).hexdigest()
