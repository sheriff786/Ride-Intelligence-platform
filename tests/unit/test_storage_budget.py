import pytest

from common import storage_budget as sb

GB = sb.GB


@pytest.fixture
def lake(monkeypatch):
    """Fake bucket: 5 GB in total, 1 GB of it under silver/rides/year=2025/month=3/."""
    sizes = {"": 5 * GB, "silver/rides/year=2025/month=3/": 1 * GB}
    monkeypatch.setattr(sb, "usage_bytes", lambda prefix="": sizes.get(prefix, 0))
    monkeypatch.setenv("LAKE_MAX_GB", "9")


def test_write_that_fits_is_allowed(lake, capsys):
    sb.reserve(3 * GB, what="silver 2025-04")
    assert "peak 8.00 GB" in capsys.readouterr().out


def test_write_past_cap_is_refused(lake):
    with pytest.raises(sb.BudgetExceeded, match="refusing"):
        sb.reserve(int(4.5 * GB), what="silver 2025-04")


def test_overwrite_counts_old_and_new_at_peak(lake, capsys):
    # settles at 5 - 1 + 3.5 = 7.5 GB, but briefly holds 8.5 GB: allowed under a 9 GB cap
    sb.reserve(int(3.5 * GB), replaces_prefix="silver/rides/year=2025/month=3/")
    assert "peak 8.50 GB, after 7.50 GB" in capsys.readouterr().out
    # 4.5 GB new would peak at 9.5 GB even though it settles at 8.5 GB: refused
    with pytest.raises(sb.BudgetExceeded):
        sb.reserve(int(4.5 * GB), replaces_prefix="silver/rides/year=2025/month=3/")


def test_cap_is_configurable(lake, monkeypatch):
    monkeypatch.setenv("LAKE_MAX_GB", "5")
    with pytest.raises(sb.BudgetExceeded):
        sb.reserve(1)          # bucket already holds 5 GB = the cap
    monkeypatch.setenv("LAKE_MAX_GB", "4")
    with pytest.raises(sb.BudgetExceeded, match="over the 4.00 GB cap"):
        sb.assert_within_cap()
