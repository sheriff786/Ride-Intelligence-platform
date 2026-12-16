import pyarrow as pa

from data_ingestion.schema_validator import REQUIRED, check_schema

_TYPES = {"timestamp": pa.timestamp("us"), "integer": pa.int32(), "floating": pa.float64(), "string": pa.large_string()}


def _schema(drop=(), extra=(), override=None):
    fields = [pa.field(n, (override or {}).get(n, _TYPES[f])) for n, f in REQUIRED.items() if n not in drop]
    return pa.schema(fields + [pa.field(n, t) for n, t in extra])


def test_required_only_schema_is_accepted():
    report = check_schema(_schema())
    assert report.ok and report.errors == [] and report.warnings == []


def test_missing_required_column_rejects():
    report = check_schema(_schema(drop=["pickup_datetime"]))
    assert not report.ok and "missing required column pickup_datetime" in report.errors


def test_wrong_type_rejects():
    report = check_schema(_schema(override={"trip_miles": pa.string()}))
    assert not report.ok and any("trip_miles" in e for e in report.errors)


def test_unknown_column_is_a_warning_not_an_error():
    report = check_schema(_schema(extra=[("new_surcharge_2026", pa.float64())]))
    assert report.ok and any("new_surcharge_2026" in w for w in report.warnings)


def test_fingerprint_changes_with_schema():
    assert check_schema(_schema()).fingerprint != check_schema(_schema(extra=[("x", pa.int8())])).fingerprint
