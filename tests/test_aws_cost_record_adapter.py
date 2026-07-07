import math
from pathlib import Path

import pytest
import yaml

from ai_index_flow.integrations.aws_cost_record_adapter import (
    AWSCostSnapshotError,
    OBSERVATION_TYPE,
    build_aws_cost_snapshot,
)


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _instance_profiles(tmp_path: Path, *, gpu_model: str = "A10G", compute_profile_id: str = "a10g_fp16_tensor_core_peak_dense_125e12") -> Path:
    return _write_yaml(
        tmp_path / "aws_instance_gpu_profiles.yaml",
        {
            "aws_instance_gpu_profiles": {
                "aws": {
                    "us-east-1": {
                        "g5.xlarge": {
                            "provider": "aws",
                            "region": "us-east-1",
                            "instance_type": "g5.xlarge",
                            "gpu_model": gpu_model,
                            "gpu_count": 1,
                            "compute_profile_id": compute_profile_id,
                        }
                    }
                }
            }
        },
    )


def _gpu_profiles(tmp_path: Path, *, include_a10g: bool = True, include_a10: bool = False) -> Path:
    profiles = {}
    if include_a10:
        profiles["A10"] = {
            "gpu_model": "A10",
            "compute_profile_id": "a10_fp16_tensor_core_peak_dense_125e12",
            "peak_flops_per_second": 125e12,
            "compute_precision": "FP16_tensor_core_peak_dense",
            "performance_source": "configured_reference_profile",
            "theoretical_or_measured": "theoretical_peak",
            "source_note": "A10 profile must not be reused for AWS A10G.",
        }
    if include_a10g:
        profiles["A10G"] = {
            "gpu_model": "A10G",
            "compute_profile_id": "a10g_fp16_tensor_core_peak_dense_125e12",
            "peak_flops_per_second": 125e12,
            "compute_precision": "FP16_tensor_core_peak_dense",
            "performance_source": "configured_reference_profile",
            "theoretical_or_measured": "theoretical_peak",
            "source_note": "A10G dense FP16 Tensor Core peak profile.",
        }
    return _write_yaml(tmp_path / "gpu_compute_profiles.yaml", {"gpu_profiles": profiles})


def _valid_price_record(**overrides):
    record = {
        "validation_status": "validated_unique_match",
        "provider": "aws",
        "service_code": "AmazonEC2",
        "region": "us-east-1",
        "instance_type": "g5.xlarge",
        "pricing_model": "on_demand",
        "operating_system": "Linux",
        "tenancy": "Shared",
        "price_per_hour": 1.006,
        "currency": "USD",
        "price_unit": "Hrs",
        "source_name": "AWS Pricing MCP Server",
        "source_record_id": "79BRGEEZC6TARVWJ",
        "retrieved_at": "2026-07-07T19:45:36Z",
    }
    record.update(overrides)
    return record


def _snapshot(tmp_path: Path, record=None, *, observed_at=None, instance_path=None, gpu_path=None):
    return build_aws_cost_snapshot(
        record or _valid_price_record(),
        observed_at=observed_at,
        aws_instance_gpu_profile_path=str(instance_path or _instance_profiles(tmp_path)),
        gpu_compute_profile_path=str(gpu_path or _gpu_profiles(tmp_path)),
    )


def test_valid_aws_price_record_is_adapted_and_computed(tmp_path):
    result = _snapshot(tmp_path)

    series = result["series"][0]
    scope = series["series_scope"]
    year_result = series["time_series"]["2026"]
    expected = (1.006 / (1 * 125e12 * 3600)) * 1e18

    assert result["schema_version"] == "1.1"
    assert result["module"] == "cloud_cost_crew"
    assert result["metric"]["unit"] == "USD_per_1e18_FLOPs"
    assert scope["provider"] == "aws"
    assert scope["instance_type"] == "g5.xlarge"
    assert scope["gpu_model"] == "A10G"
    assert scope["gpu_count"] == 1
    assert scope["compute_profile_id"] == "a10g_fp16_tensor_core_peak_dense_125e12"
    assert math.isclose(year_result["value"], expected)
    assert year_result["unit"] == "USD_per_1e18_FLOPs"


@pytest.mark.parametrize(
    "field,value",
    [
        ("validation_status", "ambiguous_match"),
        ("currency", "CNY"),
        ("price_unit", "Seconds"),
        ("price_per_hour", None),
        ("source_record_id", None),
    ],
)
def test_invalid_price_records_are_rejected(tmp_path, field, value):
    with pytest.raises(Exception):
        _snapshot(tmp_path, _valid_price_record(**{field: value}))


def test_missing_aws_g5_profile_is_rejected(tmp_path):
    instance_path = _write_yaml(tmp_path / "missing_instance.yaml", {"aws_instance_gpu_profiles": {}})

    with pytest.raises(AWSCostSnapshotError, match="AWS GPU instance profile not configured"):
        _snapshot(tmp_path, instance_path=instance_path)


def test_a10_profile_is_not_reused_for_a10g(tmp_path):
    gpu_path = _gpu_profiles(tmp_path, include_a10g=False, include_a10=True)

    with pytest.raises(AWSCostSnapshotError, match="GPU profile not configured: A10G"):
        _snapshot(tmp_path, gpu_path=gpu_path)


def test_instance_mapping_to_a10_is_rejected(tmp_path):
    instance_path = _instance_profiles(
        tmp_path,
        gpu_model="A10",
        compute_profile_id="a10_fp16_tensor_core_peak_dense_125e12",
    )

    with pytest.raises(AWSCostSnapshotError, match="Only A10G is supported"):
        _snapshot(tmp_path, instance_path=instance_path)


def test_current_snapshot_is_not_historical_annual_average(tmp_path):
    result = _snapshot(tmp_path, observed_at="2026-07-07T00:00:00Z")
    year_result = result["series"][0]["time_series"]["2026"]

    assert year_result["observation_type"] == OBSERVATION_TYPE
    assert year_result["coverage_status"] == "single_snapshot"
    assert year_result["observed_at"] == "2026-07-07T00:00:00Z"
    assert "aggregation_method" not in year_result
    assert "observed_dates" not in year_result
    assert result["series"][0]["data_quality"]["status"] == "current_snapshot_only"
