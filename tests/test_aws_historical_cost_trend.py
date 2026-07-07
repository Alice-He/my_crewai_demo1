import copy
import math
from pathlib import Path

import pytest
import yaml

from ai_index_flow.integrations import aws_historical_cost_trend
from ai_index_flow.integrations.aws_historical_cost_trend import (
    AWSHistoricalCostTrendError,
    build_aws_historical_cost_trend,
    run_aws_historical_cost_trend,
)


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _instance_profiles(tmp_path: Path) -> Path:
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
                            "gpu_model": "A10G",
                            "gpu_count": 1,
                            "compute_profile_id": "a10g_fp16_tensor_core_peak_dense_125e12",
                        }
                    }
                }
            }
        },
    )


def _gpu_profiles(tmp_path: Path) -> Path:
    return _write_yaml(
        tmp_path / "gpu_compute_profiles.yaml",
        {
            "gpu_profiles": {
                "A10G": {
                    "gpu_model": "A10G",
                    "compute_profile_id": "a10g_fp16_tensor_core_peak_dense_125e12",
                    "peak_flops_per_second": 125e12,
                    "compute_precision": "FP16_tensor_core_peak_dense",
                    "performance_source": "configured_reference_profile",
                    "theoretical_or_measured": "theoretical_peak",
                    "source_note": "A10G dense FP16 Tensor Core peak profile.",
                }
            }
        },
    )


def _snapshots():
    return {
        "provider": "aws",
        "service_code": "AmazonEC2",
        "region": "us-east-1",
        "instance_type": "g5.xlarge",
        "sampling_rule": "first_price_list_version_on_or_after_calendar_year_start",
        "snapshots": {
            "2023": _year("2023", "2023-01-27T18:15:05Z", "20230127181505"),
            "2024": _year("2024", "2024-02-05T18:42:27Z", "20240205184227"),
            "2025": _year("2025", "2025-02-03T14:52:09Z", "20250203145209"),
        },
    }


def _year(year: str, observed_at: str, version: str):
    return {
        "validation_status": "validated_unique_match",
        "target_date": f"{year}-01-01",
        "observed_at": observed_at,
        "retrieved_at": "2026-07-07T20:03:38Z",
        "price_per_hour": 1.006,
        "currency": "USD",
        "price_unit": "Hrs",
        "source_record_id": "79BRGEEZC6TARVWJ",
        "source_url": f"https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/{version}/us-east-1/index.csv",
        "source_name": "AWS Pricing MCP Server",
    }


def _build(tmp_path: Path, snapshots=None):
    return build_aws_historical_cost_trend(
        snapshots or _snapshots(),
        aws_instance_gpu_profile_path=str(_instance_profiles(tmp_path)),
        gpu_compute_profile_path=str(_gpu_profiles(tmp_path)),
    )


def test_three_valid_snapshots_generate_three_year_trend(tmp_path):
    result = _build(tmp_path)
    time_series = result["series"][0]["time_series"]

    assert result["schema_version"] == "1.1"
    assert result["module"] == "cloud_cost_crew"
    assert result["metric"]["unit"] == "USD_per_1e18_FLOPs"
    assert set(time_series) == {"2023", "2024", "2025"}


def test_each_year_preserves_observed_at_sku_and_source_url(tmp_path):
    result = _build(tmp_path)
    time_series = result["series"][0]["time_series"]

    assert time_series["2023"]["observed_dates"] == ["2023-01-27T18:15:05Z"]
    assert time_series["2024"]["observed_dates"] == ["2024-02-05T18:42:27Z"]
    assert time_series["2025"]["observed_dates"] == ["2025-02-03T14:52:09Z"]
    for year, version in {
        "2023": "20230127181505",
        "2024": "20240205184227",
        "2025": "20250203145209",
    }.items():
        assert time_series[year]["source_record_id"] == "79BRGEEZC6TARVWJ"
        assert version in time_series[year]["source_url"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("validation_status", "ambiguous_match"),
        ("currency", "EUR"),
        ("price_unit", "Quantity"),
        ("price_per_hour", None),
        ("source_record_id", ""),
        ("source_url", ""),
    ],
)
def test_invalid_year_snapshot_is_rejected(tmp_path, field, value):
    snapshots = _snapshots()
    snapshots["snapshots"]["2024"][field] = value

    with pytest.raises(AWSHistoricalCostTrendError, match="2024"):
        _build(tmp_path, snapshots)


def test_cost_unit_and_value_use_existing_formula(tmp_path):
    result = _build(tmp_path)
    value = result["series"][0]["time_series"]["2023"]["value"]
    expected = (1.006 / (1 * 125e12 * 3600)) * 1e18

    assert result["series"][0]["time_series"]["2023"]["unit"] == "USD_per_1e18_FLOPs"
    assert math.isclose(value, expected)


def test_same_price_produces_same_annual_cost_values(tmp_path):
    result = _build(tmp_path)
    values = [entry["value"] for entry in result["series"][0]["time_series"].values()]

    assert values[0] == values[1] == values[2]


def test_alibaba_output_file_is_not_modified(tmp_path):
    path = Path("output/alibaba_cost_trend.json")
    before = path.read_bytes() if path.exists() else None

    _build(tmp_path)

    after = path.read_bytes() if path.exists() else None
    assert after == before


def test_run_command_helper_does_not_call_network_or_mcp(tmp_path, monkeypatch):
    input_path = tmp_path / "snapshots.json"
    output_path = tmp_path / "trend.json"
    input_path.write_text(__import__("json").dumps(_snapshots()), encoding="utf-8")

    def fail_network(*args, **kwargs):
        raise AssertionError("network or MCP should not be called")

    monkeypatch.setattr(aws_historical_cost_trend, "verify_aws_historical_prices", fail_network, raising=False)
    monkeypatch.setattr(aws_historical_cost_trend, "run_aws_pricing_agent", fail_network, raising=False)
    result = run_aws_historical_cost_trend(input_path=str(input_path), output_path=str(output_path))

    assert output_path.exists()
    assert result["series"][0]["time_series"]["2023"]["source_record_id"] == "79BRGEEZC6TARVWJ"
