"""Verify AWS historical public price snapshots through AWS Pricing MCP."""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import urllib.request
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

from ai_index_flow.integrations.aws_pricing_mcp import (
    AWSProfileNotFoundError,
    MCPServerStartupError,
    VerificationError,
    build_aws_pricing_mcp_server_params,
    ensure_aws_profile_exists,
    ensure_mcp_dependencies_supported,
    ensure_uvx_available,
)

PROVIDER = "aws"
SERVICE_CODE = "AmazonEC2"
REGION = "us-east-1"
LOCATION = "US East (N. Virginia)"
INSTANCE_TYPE = "g5.xlarge"
OPERATING_SYSTEM = "Linux"
TENANCY = "Shared"
TERM_TYPE = "OnDemand"
PRICE_UNIT = "Hrs"
CURRENCY = "USD"
CAPACITY_STATUS = "Used"
PRE_INSTALLED_SW = "NA"
SOURCE_NAME = "AWS Pricing MCP Server"
SAMPLING_RULE = "first_price_list_version_on_or_after_calendar_year_start"
TARGET_YEARS = ("2023", "2024", "2025")
OUTPUT_PATH = "output/aws_g5_xlarge_historical_price_snapshots.json"

VALIDATED = "validated_unique_match"
UNAVAILABLE = "historical_price_list_unavailable"
AMBIGUOUS = "ambiguous_match"
INVALID = "invalid_price_record"


class AWSHistoricalPriceError(RuntimeError):
    """Raised when historical price verification cannot run."""


def verify_aws_historical_prices() -> dict[str, Any]:
    ensure_uvx_available()
    ensure_mcp_dependencies_supported()
    ensure_aws_profile_exists()

    from crewai_tools import MCPServerAdapter

    adapter = None
    try:
        adapter = MCPServerAdapter(
            build_aws_pricing_mcp_server_params(),
            "get_price_list_urls",
            connect_timeout=45,
        )
    except VerificationError:
        raise
    except Exception as exc:
        if _looks_like_missing_aws_profile(exc):
            raise AWSProfileNotFoundError(str(exc)) from exc
        raise MCPServerStartupError(str(exc)) from exc

    try:
        tool = adapter.tools["get_price_list_urls"]
        assert_get_price_list_urls_schema(tool)
        retrieved_at = _utc_now_iso()
        snapshots = {
            year: verify_historical_year(tool, year=year, retrieved_at=retrieved_at)
            for year in TARGET_YEARS
        }
        return build_historical_output(snapshots)
    finally:
        if adapter is not None:
            try:
                adapter.stop()
            except Exception:
                pass


def verify_historical_year(tool: Any, *, year: str, retrieved_at: str) -> dict[str, Any]:
    target_date = f"{year}-01-01"
    raw_urls = tool._run(
        service_code=SERVICE_CODE,
        region=REGION,
        effective_date=f"{target_date} 00:00",
    )
    price_list = select_price_list_url(raw_urls, target_date=target_date)
    if price_list is None:
        return _failure_snapshot(
            status=UNAVAILABLE,
            target_date=target_date,
            retrieved_at=retrieved_at,
            reason="No AWS price list URL was returned for the target date.",
        )

    if not price_list.get("csv"):
        return _failure_snapshot(
            status=INVALID,
            target_date=target_date,
            retrieved_at=retrieved_at,
            source_url=None,
            observed_at=price_list.get("observed_at"),
            reason="Selected AWS price list is missing a CSV source_url.",
        )

    try:
        rows, metadata = load_price_list_rows_from_url(price_list["csv"])
    except Exception as exc:
        return _failure_snapshot(
            status=UNAVAILABLE,
            target_date=target_date,
            retrieved_at=retrieved_at,
            source_url=price_list["csv"],
            observed_at=price_list.get("observed_at"),
            reason=str(exc),
        )

    return extract_historical_price_snapshot(
        rows,
        metadata=metadata,
        target_date=target_date,
        retrieved_at=retrieved_at,
        source_url=price_list["csv"],
    )


def build_historical_output(snapshots: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "provider": PROVIDER,
        "service_code": SERVICE_CODE,
        "region": REGION,
        "instance_type": INSTANCE_TYPE,
        "sampling_rule": SAMPLING_RULE,
        "snapshots": snapshots,
    }


def assert_get_price_list_urls_schema(tool: Any) -> None:
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is None or not hasattr(args_schema, "model_json_schema"):
        raise AWSHistoricalPriceError("get_price_list_urls does not expose a Pydantic args_schema.")
    schema = args_schema.model_json_schema()
    properties = schema.get("properties", {})
    required = {"service_code", "region", "effective_date"}
    missing = required - set(properties)
    if missing:
        raise AWSHistoricalPriceError(f"get_price_list_urls schema missing parameter(s): {sorted(missing)}")
    description = str(properties["effective_date"].get("description", ""))
    if "YYYY-MM-DD HH:MM" not in description:
        raise AWSHistoricalPriceError("get_price_list_urls effective_date format is not documented as expected.")


def select_price_list_url(raw_urls: str | dict[str, Any], *, target_date: str) -> dict[str, Any] | None:
    payload = _parse_json_object(raw_urls)
    candidates = _price_list_candidates(payload)
    if not candidates:
        return None

    target = _parse_target_date(target_date)
    valid_candidates = []
    for candidate in candidates:
        observed_at = candidate.get("observed_at") or _observed_at_from_url(candidate.get("csv") or candidate.get("json"))
        if observed_at is None:
            continue
        observed = _parse_observed_at(observed_at)
        if observed >= target:
            normalized = dict(candidate)
            normalized["observed_at"] = observed_at
            valid_candidates.append((observed, normalized))

    if not valid_candidates:
        return None
    return sorted(valid_candidates, key=lambda item: item[0])[0][1]


def load_price_list_rows_from_url(source_url: str) -> tuple[list[dict[str, str]], dict[str, str]]:
    with urllib.request.urlopen(source_url, timeout=120) as response:
        text = io.TextIOWrapper(response, encoding="utf-8", newline="")
        return parse_price_list_csv(text)


def parse_price_list_csv(lines: Iterable[str]) -> tuple[list[dict[str, str]], dict[str, str]]:
    reader = csv.reader(lines)
    metadata: dict[str, str] = {}
    headers: list[str] | None = None
    matches: list[dict[str, str]] = []

    for line_number, row in enumerate(reader, start=1):
        if line_number <= 5:
            if len(row) >= 2:
                metadata[row[0]] = row[1]
            continue
        if line_number == 6:
            headers = row
            continue
        if headers is None:
            continue
        record = dict(zip(headers, row))
        if _is_target_price_row(record):
            matches.append(record)
    return matches, metadata


def extract_historical_price_snapshot(
    rows: list[dict[str, str]],
    *,
    metadata: dict[str, str],
    target_date: str,
    retrieved_at: str,
    source_url: str | None,
) -> dict[str, Any]:
    observed_at = metadata.get("Publication Date") or _observed_at_from_url(source_url)
    if not source_url:
        return _failure_snapshot(
            status=INVALID,
            target_date=target_date,
            retrieved_at=retrieved_at,
            observed_at=observed_at,
            source_url=source_url,
            reason="Missing official AWS source_url.",
        )
    if not rows:
        return _failure_snapshot(
            status=UNAVAILABLE,
            target_date=target_date,
            retrieved_at=retrieved_at,
            observed_at=observed_at,
            source_url=source_url,
            reason="No matching AWS historical price rows were found.",
        )
    if len(rows) > 1:
        return _failure_snapshot(
            status=AMBIGUOUS,
            target_date=target_date,
            retrieved_at=retrieved_at,
            observed_at=observed_at,
            source_url=source_url,
            reason=f"{len(rows)} matching AWS historical price rows remained after deterministic filters.",
        )

    row = rows[0]
    invalid_reason = _invalid_price_row_reason(row)
    if invalid_reason:
        return _failure_snapshot(
            status=INVALID,
            target_date=target_date,
            retrieved_at=retrieved_at,
            observed_at=observed_at,
            source_url=source_url,
            reason=invalid_reason,
        )

    price = Decimal(row["PricePerUnit"])
    return {
        "validation_status": VALIDATED,
        "target_date": target_date,
        "observed_at": observed_at,
        "retrieved_at": retrieved_at,
        "price_per_hour": float(price),
        "currency": CURRENCY,
        "price_unit": PRICE_UNIT,
        "source_record_id": row["SKU"],
        "source_url": source_url,
        "source_name": SOURCE_NAME,
        "price_list_version": metadata.get("Version") or _version_from_url(source_url),
        "price_effective_date": row.get("EffectiveDate"),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    try:
        result = verify_aws_historical_prices()
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "failure_category": exc.__class__.__name__,
                    "reason": str(exc),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _is_target_price_row(row: dict[str, str]) -> bool:
    return (
        row.get("TermType") == TERM_TYPE
        and row.get("Instance Type") == INSTANCE_TYPE
        and row.get("Region Code") == REGION
        and row.get("Location") == LOCATION
        and row.get("Operating System") == OPERATING_SYSTEM
        and row.get("Tenancy") == TENANCY
        and row.get("Unit") == PRICE_UNIT
        and row.get("Currency") == CURRENCY
        and row.get("CapacityStatus") == CAPACITY_STATUS
        and row.get("Pre Installed S/W") == PRE_INSTALLED_SW
    )


def _invalid_price_row_reason(row: dict[str, str]) -> str | None:
    expected = {
        "SKU": None,
        "TermType": TERM_TYPE,
        "Instance Type": INSTANCE_TYPE,
        "Region Code": REGION,
        "Location": LOCATION,
        "Operating System": OPERATING_SYSTEM,
        "Tenancy": TENANCY,
        "Unit": PRICE_UNIT,
        "Currency": CURRENCY,
    }
    for field, expected_value in expected.items():
        value = row.get(field)
        if expected_value is None:
            if not value:
                return f"Missing required field: {field}"
        elif value != expected_value:
            return f"Expected {field}={expected_value!r}, got {value!r}"
    try:
        price = Decimal(row.get("PricePerUnit", ""))
    except (InvalidOperation, ValueError):
        return "Invalid PricePerUnit"
    if price <= 0:
        return "PricePerUnit must be positive"
    return None


def _failure_snapshot(
    *,
    status: str,
    target_date: str,
    retrieved_at: str,
    reason: str,
    observed_at: str | None = None,
    source_url: str | None = None,
) -> dict[str, Any]:
    return {
        "validation_status": status,
        "target_date": target_date,
        "observed_at": observed_at,
        "retrieved_at": retrieved_at,
        "price_per_hour": None,
        "currency": None,
        "price_unit": None,
        "source_record_id": None,
        "source_url": source_url,
        "source_name": SOURCE_NAME,
        "failure_reason": reason,
    }


def _parse_json_object(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise AWSHistoricalPriceError("get_price_list_urls response must be a JSON object.")
    return payload


def _price_list_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "versions" in payload and isinstance(payload["versions"], list):
        return [item for item in payload["versions"] if isinstance(item, dict)]
    if "price_lists" in payload and isinstance(payload["price_lists"], list):
        return [item for item in payload["price_lists"] if isinstance(item, dict)]
    if payload.get("csv") or payload.get("json"):
        return [payload]
    return []


def _parse_target_date(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=UTC)


def _parse_observed_at(value: str) -> datetime:
    if re.fullmatch(r"\d{14}", value):
        return datetime.strptime(value, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    if value.endswith("Z"):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def _observed_at_from_url(url: str | None) -> str | None:
    version = _version_from_url(url)
    if version is None:
        return None
    return datetime.strptime(version, "%Y%m%d%H%M%S").replace(tzinfo=UTC).isoformat().replace("+00:00", "Z")


def _version_from_url(url: str | None) -> str | None:
    if not url:
        return None
    match = re.search(r"/AmazonEC2/(\d{14})/", url)
    return match.group(1) if match else None


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _looks_like_missing_aws_profile(exc: Exception) -> bool:
    message = str(exc).lower()
    return "profile" in message and ("not found" in message or "could not be found" in message)


if __name__ == "__main__":
    raise SystemExit(main())
