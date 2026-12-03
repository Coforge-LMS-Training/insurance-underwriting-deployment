import pytest

from underwriting.providers import ExternalRecords, load_records
from underwriting.resilience import ConfigurationError
from underwriting.schemas import PropertyRecord

RECORDS = ExternalRecords(
    property_records={"BUS-002": PropertyRecord(record_id="PROP-BUS-002", sprinklered=False)},
    claims_history={},
)


def test_load_records_default_path_reads_external_records():
    assert load_records().find_property_record("BUS-002") == PropertyRecord(
        record_id="PROP-BUS-002",
        year_built=1962,
        construction="joisted_masonry",
        sprinklered=False,
        protection_class=3,
    )


def test_load_records_missing_file_raises_configuration_error(tmp_path):
    with pytest.raises(ConfigurationError):
        load_records(tmp_path / "missing.json")


def test_load_records_invalid_record_raises_configuration_error(tmp_path):
    path = tmp_path / "records.json"
    # A record must have a record_id, and "unknown" is not a yes/no answer.
    path.write_text(
        '{"property_records": {"BUS-002": {"record_id": "P", "sprinklered": "unknown"}}, '
        '"claims_history": {}}'
    )

    with pytest.raises(ConfigurationError):
        load_records(path)


def test_find_property_record_known_business_returns_record():
    assert RECORDS.find_property_record("BUS-002") == PropertyRecord(
        record_id="PROP-BUS-002", sprinklered=False
    )


def test_find_property_record_unknown_business_returns_none():
    assert RECORDS.find_property_record("BUS-999") is None


def test_find_claims_history_unknown_business_returns_none():
    assert RECORDS.find_claims_history("BUS-999") is None


def test_load_records_record_missing_a_field_loads_as_none(tmp_path):
    path = tmp_path / "records.json"
    path.write_text('{"property_records": {"BUS-002": {"record_id": "P"}}, "claims_history": {}}')

    assert load_records(path).find_property_record("BUS-002") == PropertyRecord(record_id="P")
