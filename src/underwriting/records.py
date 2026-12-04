"""External records: the property and claims records enrichment looks up for a business.

Enrichment depends on the `RecordsProvider` interface, so a real property-data or loss-run
service could replace the mocked JSON file without changing the agent.
"""

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from underwriting.errors import ConfigurationError
from underwriting.schemas import ClaimsHistory, PropertyRecord

DEFAULT_RECORDS_PATH = Path(__file__).resolve().parents[2] / "data" / "external_records.json"


class RecordsProvider(Protocol):
    """Looks up records by business_id; None means the source has no record for it."""

    def find_property_record(self, business_id: str) -> PropertyRecord | None: ...

    def find_claims_history(self, business_id: str) -> ClaimsHistory | None: ...


class ExternalRecords(BaseModel):
    """Both sources in memory, keyed by business_id (the shape of external_records.json)."""

    model_config = ConfigDict(frozen=True)

    property_records: dict[str, PropertyRecord]
    claims_history: dict[str, ClaimsHistory]

    def find_property_record(self, business_id: str) -> PropertyRecord | None:
        return self.property_records.get(business_id)

    def find_claims_history(self, business_id: str) -> ClaimsHistory | None:
        return self.claims_history.get(business_id)


def load_records(path: Path = DEFAULT_RECORDS_PATH) -> ExternalRecords:
    try:
        return ExternalRecords.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        raise ConfigurationError(f"Invalid records file {path}: {error}") from error
