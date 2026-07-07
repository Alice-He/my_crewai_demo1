"""Build AWS historical cloud cost trend from verified price snapshots."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ai_index_flow.crews.cost_crew.tools.cloud_cost_tool import (
    METRIC_UNIT,
    compute_single_record_cost,
)
from ai_index_flow.integrations.aws_cost_record_adapter import (
    DEFAULT_AWS_INSTANCE_GPU_PROFILE_PATH,
    DEFAULT_GPU_COMPUTE_PROFILE_PATH,
    SUPPORTED_INSTANCE_TYPE,
    SUPPORTED_PRICING_MODEL,
    SUPPORTED_PROVIDER,
    SUPPORTED_REGION,
    _load_aws_instance_gpu_profile,
    _load_gpu_compute_profile,
)
from ai_index_flow.integrations.aws_historical_price import (
    CURRENCY,
    INSTANCE_TYPE,
    PRICE_UNIT,
    PROVIDER,
    REGION,
    SERVICE_CODE,
    SOURCE_NAME,
    TARGET_YEARS,
    VALIDATED,
)

DEFAULT_HISTORICAL_PRICE_SNAPSHOT_PATH = "output/aws_g5_xlarge_historical_price_snapshots.json"
DEFAULT_AWS_HISTORICAL_COST_TREND_OUTPUT_PATH = "output/aws_g5_xlarge_cost_trend.json"
AGGREGATION_METHOD = "annual_single_official_price_list_snapshot"
DATA_QUALITY_STATUS = "historical_price_list_snapshot_series"
DATA_QUALITY_WARNING = (
    "Each annual value is derived from the first available AWS official price-list "
    "version on or after January 1 of that calendar year."
)


class AWSHistoricalCostTrendError(ValueError):
    """Raised when verified historical snapshots cannot be converted to cost trend."""


def build_aws_historical_cost_trend(
    historical_price_snapshots: dict[str, Any],
    *,
    aws_instance_gpu_profile_path: str = DEFAULT_AWS_INSTANCE_GPU_PROFILE_PATH,
    gpu_compute_profile_path: str = DEFAULT_GPU_COMPUTE_PROFILE_PATH,
) -> dict[str, Any]:
    _validate_top_level(historical_price_snapshots)
    instance_profile = _load_aws_instance_gpu_profile(
        aws_instance_gpu_profile_path,
        provider=SUPPORTED_PROVIDER,
        region=SUPPORTED_REGION,
        instance_type=SUPPORTED_INSTANCE_TYPE,
    )
    gpu_profile = _load_gpu_compute_profile(
        gpu_compute_profile_path,
        gpu_model=instance_profile["gpu_model"],
        compute_profile_id=instance_profile["compute_profile_id"],
    )

    time_series: dict[str, dict[str, Any]] = {}
    source_records: dict[str, dict[str, Any]] = {}
    for year in TARGET_YEARS:
        snapshot = historical_price_snapshots.get("snapshots", {}).get(year)
        if not isinstance(snapshot, dict):
            raise AWSHistoricalCostTrendError(f"Missing historical price snapshot for {year}")
        _validate_year_snapshot(year, snapshot)

        calculation = compute_single_record_cost(
            price_per_hour=float(snapshot["price_per_hour"]),
            gpu_count=int(instance_profile["gpu_count"]),
            peak_flops_per_second=float(gpu_profile["peak_flops_per_second"]),
            fx_rate=1.0,
        )
        time_series[year] = {
            "value": calculation["cost_per_1e18_flops"],
            "unit": METRIC_UNIT,
            "observation_count": 1,
            "observed_dates": [snapshot["observed_at"]],
            "retrieved_at": [snapshot.get("retrieved_at")],
            "aggregation_method": AGGREGATION_METHOD,
            "coverage_status": "single_snapshot",
            "source_record_id": snapshot["source_record_id"],
            "source_url": snapshot["source_url"],
            "price_per_hour": float(snapshot["price_per_hour"]),
            "price_unit": snapshot["price_unit"],
            "currency": snapshot["currency"],
        }
        source_records[year] = {
            "observed_at": snapshot["observed_at"],
            "source_record_id": snapshot["source_record_id"],
            "source_url": snapshot["source_url"],
            "price_per_hour": float(snapshot["price_per_hour"]),
            "currency": snapshot["currency"],
            "price_unit": snapshot["price_unit"],
        }

    series_scope = {
        "provider": PROVIDER,
        "region": REGION,
        "instance_type": INSTANCE_TYPE,
        "gpu_model": instance_profile["gpu_model"],
        "gpu_count": int(instance_profile["gpu_count"]),
        "compute_profile_id": gpu_profile["compute_profile_id"],
        "compute_precision": gpu_profile["compute_precision"],
        "pricing_model": SUPPORTED_PRICING_MODEL,
    }

    return {
        "schema_version": "1.1",
        "module": "cloud_cost_crew",
        "metric": {
            "id": "theoretical_unit_compute_rental_cost",
            "name_zh": "理论单位算力租赁成本",
            "unit": METRIC_UNIT,
            "formula": "(price_per_hour_usd / (gpu_count * peak_flops_per_second * 3600)) * 1e18",
        },
        "series": [
            {
                "series_scope": series_scope,
                "source_summary": {
                    "source_name": SOURCE_NAME,
                    "currency": CURRENCY,
                    "pricing_basis": "instance_hour",
                    "sampling_rule": historical_price_snapshots["sampling_rule"],
                    "annual_source_records": source_records,
                },
                "field_sources": {
                    "price": "aws_historical_price_snapshots_file",
                    "source_record_id": "aws_historical_price_snapshots_file",
                    "source_url": "aws_historical_price_snapshots_file",
                    "gpu_model": "aws_instance_gpu_profiles_yaml",
                    "gpu_count": "aws_instance_gpu_profiles_yaml",
                    "compute_profile_id": "gpu_compute_profiles_yaml",
                    "compute_precision": "gpu_compute_profiles_yaml",
                },
                "data_quality": {
                    "status": DATA_QUALITY_STATUS,
                    "warnings": [DATA_QUALITY_WARNING],
                },
                "time_series": time_series,
            }
        ],
    }


def run_aws_historical_cost_trend(
    *,
    input_path: str = DEFAULT_HISTORICAL_PRICE_SNAPSHOT_PATH,
    output_path: str = DEFAULT_AWS_HISTORICAL_COST_TREND_OUTPUT_PATH,
) -> dict[str, Any]:
    historical_snapshots = _read_json(input_path)
    result = build_aws_historical_cost_trend(historical_snapshots)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        result = run_aws_historical_cost_trend()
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
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _read_json(path: str) -> dict[str, Any]:
    json_path = Path(path)
    if not json_path.exists():
        raise FileNotFoundError(f"Historical AWS price snapshot file not found: {path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AWSHistoricalCostTrendError("Historical AWS price snapshot file must contain a JSON object")
    return data


def _validate_top_level(data: dict[str, Any]) -> None:
    expected = {
        "provider": PROVIDER,
        "service_code": SERVICE_CODE,
        "region": REGION,
        "instance_type": INSTANCE_TYPE,
    }
    for field, expected_value in expected.items():
        if data.get(field) != expected_value:
            raise AWSHistoricalCostTrendError(f"Expected {field}={expected_value!r}, got {data.get(field)!r}")
    if data.get("sampling_rule") != "first_price_list_version_on_or_after_calendar_year_start":
        raise AWSHistoricalCostTrendError("Unexpected historical price sampling_rule")


def _validate_year_snapshot(year: str, snapshot: dict[str, Any]) -> None:
    checks = {
        "validation_status": snapshot.get("validation_status") == VALIDATED,
        "currency": snapshot.get("currency") == CURRENCY,
        "price_unit": snapshot.get("price_unit") == PRICE_UNIT,
        "price_per_hour": _is_positive_number(snapshot.get("price_per_hour")),
        "source_record_id": bool(snapshot.get("source_record_id")),
        "source_url": bool(snapshot.get("source_url")),
        "observed_at": bool(snapshot.get("observed_at")),
    }
    failed = [field for field, ok in checks.items() if not ok]
    if failed:
        raise AWSHistoricalCostTrendError(f"Historical price snapshot {year} is not eligible: {', '.join(failed)}")


def _is_positive_number(value: Any) -> bool:
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
