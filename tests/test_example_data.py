import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from examples.industry_data import fingerprint, parse_monthly


def archive(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        handle.writestr("mock.csv", text.encode())
    return buffer.getvalue()


def test_only_monthly_value_weighted_section():
    dates = pd.period_range("1999-12", "2025-12", freq="M")
    rows = pd.DataFrame(1.0, index=dates.strftime("%Y%m"), columns=list("ABCDEFGHIJ"))
    header = "preamble\n  Average Value Weighted Returns -- Monthly\n"
    body = (
        header
        + rows.to_csv()
        + "\n Average Equal Weighted Returns -- Monthly\n"
        + (rows * 20).to_csv()
    )
    parsed = parse_monthly(archive(body))
    assert parsed.shape == (313, 10)
    np.testing.assert_allclose(parsed, 0.01)
    assert fingerprint(parsed) != fingerprint(2 * parsed)
    for bad in (body.replace("1.0,", "-99.99,", 1), header + rows.iloc[:-1].to_csv(), "bad header"):
        with pytest.raises(ValueError):
            parse_monthly(archive(bad))
