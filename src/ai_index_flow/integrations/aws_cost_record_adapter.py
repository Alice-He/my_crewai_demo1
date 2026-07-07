"""Adapt a validated AWS pricing record into the cloud cost snapshot schema."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ai_index_flow.crews.cost_crew.tools.cloud_cost_tool import (
    METRIC_UNIT,
    compute_single_record_cost,
)
from ai_index_flow.integrations.aws_pricing_agent import (
    AWSPublicPriceRecord,
    run_aws_pricing_agent,
)

DEFAULT_AWS_INSTANCE_GPU_PROFILE_PATH = "document/cost/config/aws_instance_gpu_profiles.yaml"
DEFAULT_GPU_COMPUTE_PROFILE_PATH = "document/cost/config/gpu_compute_profiles.yaml"
DEFAULT_AWS_COST_SNAPSHOT_OUTPUT_PATH = "output/aws_g5_xlarge_cost_snapshot.json"

SUPPORTED_PROVIDER = "aws"
SUPPORTED_SERVICE_CODE = "AmazonEC2"
SUPPORTED_REGION = "us-east-1"
SUPPORTED_INSTANCE_TYPE = "g5.xlarge"
SUPPORTED_GPU_MODEL = "A10G"
SUPPORTED_PRICING_MODEL = "on_demand"
OBSERVATION_TYPE = "current_public_price_snapshot"


class AWSCostSnapshotError(ValueError):
    """Raised when an AWS price record cannot be adapted safely."""


def build_aws_cost_snapshot(
    pricing_record: dict[str, Any] | AWSPublicPriceRecord,
    *,
    observed_at: str | None = None,
    aws_instance_gpu_profile_path: str = DEFAULT_AWS_INSTANCE_GPU_PROFILE_PATH,
    gpu_compute_profile_path: str = DEFAULT_GPU_COMPUTE_PROFILE_PATH,
) -> dict[str, Any]:
    record = _normalize_pricing_record(pricing_record)
    _validate_pricing_record(record)

    snapshot_observed_at = observed_at or record.retrieved_at
    year = _extract_year(snapshot_observed_at)

    instance_profile = _load_aws_instance_gpu_profile(
        aws_instance_gpu_profile_path,
        provider=record.provider,
        region=record.region,
        instance_type=record.instance_type,
    )
    gpu_profile = _load_gpu_compute_profile(
        gpu_compute_profile_path,
        gpu_model=instance_profile["gpu_model"],
        compute_profile_id=instance_profile["compute_profile_id"],
    )

    calculation = compute_single_record_cost(
        price_per_hour=float(record.price_per_hour),
        gpu_count=int(instance_profile["gpu_count"]),
        peak_flops_per_second=float(gpu_profile["peak_flops_per_second"]),
        fx_rate=1.0,
    )

    series_scope = {
        "provider": record.provider,
        "region": record.region,
        "instance_type": record.instance_type,
        "gpu_model": instance_profile["gpu_model"],
        "gpu_count": int(instance_profile["gpu_count"]),
        "compute_profile_id": gpu_profile["compute_profile_id"],
        "compute_precision": gpu_profile["compute_precision"],
        "pricing_model": record.pricing_model,
    }

    return {
        "schema_version": "1.1",
        "module": "cloud_cost_crew",
        "metric": {
            "id": "theoretical_unit_compute_rental_cost",
            "unit": METRIC_UNIT,
            "formula": "(price_per_hour_usd / (gpu_count * peak_flops_per_second * 3600)) * 1e18",
        },
        "series": [
            {
                "series_scope": series_scope,
                "source_summary": {
                    "source_name": record.source_name,
                    "source_record_id": record.source_record_id,
                    "currency": record.currency,
                    "price_unit": record.price_unit,
                    "price_per_hour_usd": float(record.price_per_hour),
                    "pricing_basis": "instance_hour",
                    "observation_type": OBSERVATION_TYPE,
                    "gpu_profile_source_url": gpu_profile.get("source_url"),
                    "instance_gpu_profile_source_url": instance_profile.get("source_url"),
                },
                "field_sources": {
                    "price": "aws_pricing_collector_agent",
                    "source_record_id": "aws_pricing_collector_agent",
                    "gpu_model": "aws_instance_gpu_profiles_yaml",
                    "gpu_count": "aws_instance_gpu_profiles_yaml",
                    "compute_profile_id": "gpu_compute_profiles_yaml",
                    "compute_precision": "gpu_compute_profiles_yaml",
                    "observed_at": "explicit_input" if observed_at else "pricing_record_retrieved_at",
                },
                "data_quality": {
                    "status": "current_snapshot_only",
                    "warnings": [
                        "This is a current public price snapshot only and must not be interpreted as a historical annual average.",
                    ],
                },
                "time_series": {
                    year: {
                        "value": calculation["cost_per_1e18_flops"],
                        "unit": METRIC_UNIT,
                        "observation_type": OBSERVATION_TYPE,
                        "coverage_status": "single_snapshot",
                        "observed_at": snapshot_observed_at,
                        "retrieved_at": record.retrieved_at,
                    }
                },
            }
        ],
    }


def run_aws_cost_snapshot() -> dict[str, Any]:
    pricing_record = run_aws_pricing_agent()
    return build_aws_cost_snapshot(pricing_record)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    try:
        snapshot = run_aws_cost_snapshot()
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

    output_path = Path(DEFAULT_AWS_COST_SNAPSHOT_OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    return 0


def _normalize_pricing_record(pricing_record: dict[str, Any] | AWSPublicPriceRecord) -> AWSPublicPriceRecord:
    if isinstance(pricing_record, AWSPublicPriceRecord):
        return pricing_record
    return AWSPublicPriceRecord.model_validate(pricing_record)


def _validate_pricing_record(record: AWSPublicPriceRecord) -> None:
    checks = {
        "validation_status": record.validation_status == "validated_unique_match",
        "provider": record.provider == SUPPORTED_PROVIDER,
        "service_code": record.service_code == SUPPORTED_SERVICE_CODE,
        "region": record.region == SUPPORTED_REGION,
        "instance_type": record.instance_type == SUPPORTED_INSTANCE_TYPE,
        "pricing_model": record.pricing_model == SUPPORTED_PRICING_MODEL,
        "currency": record.currency == "USD",
        "price_unit": record.price_unit == "Hrs",
        "price_per_hour": record.price_per_hour is not None and record.price_per_hour > 0,
        "source_record_id": bool(record.source_record_id),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AWSCostSnapshotError(f"AWS pricing record is not eligible for cost calculation: {', '.join(failed)}")


def _load_yaml(path: str) -> dict[str, Any]:
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise AWSCostSnapshotError(f"Config file must contain a mapping: {path}")
    return data


def _load_aws_instance_gpu_profile(
    path: str,
    *,
    provider: str,
    region: str,
    instance_type: str,
) -> dict[str, Any]:
    profiles = _load_yaml(path).get("aws_instance_gpu_profiles")
    try:
        profile = profiles[provider][region][instance_type]
    except Exception as exc:
        raise AWSCostSnapshotError(f"AWS GPU instance profile not configured: {provider}/{region}/{instance_type}") from exc
    if not isinstance(profile, dict):
        raise AWSCostSnapshotError(f"AWS GPU instance profile must be a mapping: {provider}/{region}/{instance_type}")
    required = ["provider", "region", "instance_type", "gpu_model", "gpu_count", "compute_profile_id"]
    missing = [field for field in required if field not in profile]
    if missing:
        raise AWSCostSnapshotError(f"AWS GPU instance profile missing required field(s): {', '.join(missing)}")
    if profile["gpu_model"] != SUPPORTED_GPU_MODEL:
        raise AWSCostSnapshotError("Only A10G is supported for AWS g5.xlarge; refusing to reuse another GPU profile.")
    if not str(profile["compute_profile_id"]).startswith("a10g_"):
        raise AWSCostSnapshotError("AWS g5.xlarge must use an A10G compute_profile_id, not A10 or another profile.")
    if int(profile["gpu_count"]) <= 0:
        raise AWSCostSnapshotError("AWS GPU instance profile gpu_count must be positive")
    return dict(profile)


def _load_gpu_compute_profile(path: str, *, gpu_model: str, compute_profile_id: str) -> dict[str, Any]:
    profiles = _load_yaml(path).get("gpu_profiles")
    if not isinstance(profiles, dict):
        raise AWSCostSnapshotError("gpu_profiles config must be a mapping")
    profile = profiles.get(gpu_model)
    if not isinstance(profile, dict):
        raise AWSCostSnapshotError(f"GPU profile not configured: {gpu_model}")
    if profile.get("gpu_model") != SUPPORTED_GPU_MODEL:
        raise AWSCostSnapshotError("AWS g5.xlarge requires the A10G GPU profile.")
    if profile.get("compute_profile_id") != compute_profile_id:
        raise AWSCostSnapshotError(
            f"GPU compute_profile_id mismatch: expected {compute_profile_id}, got {profile.get('compute_profile_id')}"
        )
    if not str(profile["compute_profile_id"]).startswith("a10g_"):
        raise AWSCostSnapshotError("Refusing to reuse non-A10G compute profile for AWS g5.xlarge.")
    if float(profile["peak_flops_per_second"]) <= 0:
        raise AWSCostSnapshotError("GPU profile peak_flops_per_second must be positive")
    return dict(profile)


def _extract_year(value: str) -> str:
    try:
        if value.endswith("Z"):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        else:
            parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise AWSCostSnapshotError(f"observed_at/retrieved_at must be an ISO-8601 timestamp or date: {value}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return str(parsed.year)


if __name__ == "__main__":
    raise SystemExit(main())
