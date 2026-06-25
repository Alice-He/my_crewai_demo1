"""Cloud Cost Tool 的确定性单元测试。"""

import csv
import math
from pathlib import Path

import pytest
import yaml

from ai_index_flow.crews.cost_crew.tools.cloud_cost_tool import (
    compute_cloud_cost_trend,
    compute_single_record_cost,
)


def _write_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _provider_config(tmp_path: Path, currency: str = "CNY") -> Path:
    path = tmp_path / "providers.yaml"
    _write_yaml(
        path,
        {
            "providers": {
                "alibaba_cloud": {
                    "region": "cn-shanghai",
                    "pricing_model": "on_demand",
                    "default_gpu_count": 1,
                    "fx": {
                        "source_currency": currency,
                        "target_currency": "USD",
                        "quote_convention": f"{currency}_per_USD",
                        "rate": 7.2,
                        "method": "fixed_reference_rate",
                        "reference": "test reference rate",
                    },
                    "default_instance_type": "unknown",
                    "source_name": "Alibaba Cloud public pricing snapshot",
                    "source_url": None,
                    "pricing_basis": "instance_hour",
                }
            }
        },
    )
    return path


def _gpu_config(tmp_path: Path, include_a10: bool = True) -> Path:
    path = tmp_path / "gpu_compute_profiles.yaml"
    profiles = {}
    if include_a10:
        profiles["A10"] = {
            "gpu_model": "A10",
            "compute_profile_id": "a10_fp16_tensor_core_peak_dense_125e12",
            "peak_flops_per_second": 125e12,
            "compute_precision": "FP16_tensor_core_peak_dense",
            "performance_source": "configured_reference_profile",
            "theoretical_or_measured": "theoretical_peak",
            "source_note": "125e12 对应未启用结构化稀疏性的 FP16 Tensor Core 理论峰值。",
        }
    _write_yaml(path, {"gpu_profiles": profiles})
    return path


def test_single_a10_record_cost_matches_formula():
    result = compute_single_record_cost(
        price_per_hour=20,
        gpu_count=1,
        peak_flops_per_second=125e12,
        fx_rate=7.2,
    )

    expected = ((20 / 7.2) / (1 * 125e12 * 3600)) * 1e18
    assert math.isclose(result["cost_per_1e18_flops"], expected)


def test_annual_grouping_keeps_distinct_series_scope_separate(tmp_path):
    csv_path = tmp_path / "cost.csv"
    _write_csv(
        csv_path,
        [
            {"date": "2024-01", "gpu": "A10", "price_per_hour_cny": 16, "region": "cn-shanghai"},
            {"date": "2024-06", "gpu": "A10", "price_per_hour_cny": 14, "region": "cn-beijing"},
        ],
    )

    result = compute_cloud_cost_trend(
        csv_path=str(csv_path),
        provider_config_path=str(_provider_config(tmp_path)),
        gpu_compute_config_path=str(_gpu_config(tmp_path)),
    )

    assert len(result["series"]) == 2
    assert {series["series_scope"]["region"] for series in result["series"]} == {
        "cn-shanghai",
        "cn-beijing",
    }


def test_single_year_observation_is_single_snapshot(tmp_path):
    csv_path = tmp_path / "cost.csv"
    _write_csv(csv_path, [{"date": "2025-01", "gpu": "A10", "price_per_hour_cny": 13.2}])

    result = compute_cloud_cost_trend(
        csv_path=str(csv_path),
        provider_config_path=str(_provider_config(tmp_path)),
        gpu_compute_config_path=str(_gpu_config(tmp_path)),
    )

    year_result = result["series"][0]["time_series"]["2025"]
    assert year_result["observation_count"] == 1
    assert year_result["coverage_status"] == "single_snapshot"


def test_default_output_has_no_debug_or_audit(tmp_path):
    csv_path = tmp_path / "cost.csv"
    _write_csv(csv_path, [{"date": "2023-01", "gpu": "A10", "price_per_hour_cny": 20}])

    result = compute_cloud_cost_trend(
        csv_path=str(csv_path),
        provider_config_path=str(_provider_config(tmp_path)),
        gpu_compute_config_path=str(_gpu_config(tmp_path)),
        include_audit=False,
    )

    assert "debug" not in result
    assert "audit" not in result
    series = result["series"][0]
    source_summary = series["source_summary"]
    assert source_summary["fx"]["rate"] == 7.2
    assert source_summary["fx"]["quote_convention"] == "CNY_per_USD"
    assert source_summary["fx"]["method"] == "fixed_reference_rate"
    assert "exchange_rate_to_usd" not in source_summary
    assert "exchange_rate_method" not in source_summary
    assert "exchange_rate_reference" not in source_summary
    assert series["time_series"]["2023"]["retrieved_at"] == [None]
    assert series["time_series"]["2023"]["processed_at"]
    assert "observed_at" not in series["time_series"]["2023"]
    assert series["field_sources"]["retrieved_at"] == "null"
    assert series["field_sources"]["processed_at"] == "runtime_generated"
    assert series["data_quality"]["status"] == "prototype_incomplete_metadata"


def test_missing_gpu_profile_unknown_currency_and_missing_fields_error(tmp_path):
    provider_path = _provider_config(tmp_path)
    missing_gpu_path = _gpu_config(tmp_path, include_a10=False)
    csv_path = tmp_path / "cost.csv"
    _write_csv(csv_path, [{"date": "2023-01", "gpu": "A10", "price_per_hour_cny": 20}])

    with pytest.raises(ValueError, match="GPU profile not configured"):
        compute_cloud_cost_trend(str(csv_path), str(provider_path), str(missing_gpu_path))

    usd_provider_path = _provider_config(tmp_path, currency="USD")
    with pytest.raises(ValueError, match="Missing required price field"):
        compute_cloud_cost_trend(str(csv_path), str(usd_provider_path), str(_gpu_config(tmp_path)))

    missing_field_csv = tmp_path / "missing.csv"
    _write_csv(missing_field_csv, [{"date": "2023-01", "price_per_hour_cny": 20}])
    with pytest.raises(ValueError, match="gpu or gpu_model"):
        compute_cloud_cost_trend(str(missing_field_csv), str(provider_path), str(_gpu_config(tmp_path)))


def test_extended_csv_fields_override_yaml_defaults(tmp_path):
    csv_path = tmp_path / "extended.csv"
    _write_csv(
        csv_path,
        [
            {
                "date": "2024-01",
                "observed_at": "2024-01",
                "retrieved_at": "2024-02-01T00:00:00Z",
                "provider": "alibaba_cloud",
                "region": "cn-beijing",
                "instance_type": "ecs.gn7i-c8g1.2xlarge",
                "gpu": "A10",
                "gpu_count": 2,
                "pricing_model": "spot",
                "price_per_hour": 30,
                "currency": "CNY",
                "source_url": "https://example.com/pricing",
                "source_record_id": "sku-001",
            }
        ],
    )

    result = compute_cloud_cost_trend(
        csv_path=str(csv_path),
        provider_config_path=str(_provider_config(tmp_path)),
        gpu_compute_config_path=str(_gpu_config(tmp_path)),
    )

    series = result["series"][0]
    assert series["series_scope"]["region"] == "cn-beijing"
    assert series["series_scope"]["instance_type"] == "ecs.gn7i-c8g1.2xlarge"
    assert series["series_scope"]["gpu_count"] == 2
    assert series["series_scope"]["pricing_model"] == "spot"
    assert series["source_summary"]["source_url"] == "https://example.com/pricing"
    assert series["source_summary"]["source_record_id"] == "sku-001"
    assert series["field_sources"]["region"] == "csv"
    assert series["field_sources"]["instance_type"] == "csv"
    assert series["field_sources"]["gpu_count"] == "csv"
    assert series["field_sources"]["retrieved_at"] == "csv"
    assert series["time_series"]["2024"]["retrieved_at"] == ["2024-02-01T00:00:00Z"]
    assert series["time_series"]["2024"]["processed_at"]
    assert "observed_at" not in series["time_series"]["2024"]


def test_different_instance_type_and_gpu_count_are_not_aggregated(tmp_path):
    csv_path = tmp_path / "scopes.csv"
    _write_csv(
        csv_path,
        [
            {
                "date": "2024-01",
                "gpu": "A10",
                "gpu_count": 1,
                "instance_type": "type-a",
                "price_per_hour_cny": 16,
            },
            {
                "date": "2024-02",
                "gpu": "A10",
                "gpu_count": 2,
                "instance_type": "type-a",
                "price_per_hour_cny": 30,
            },
            {
                "date": "2024-03",
                "gpu": "A10",
                "gpu_count": 1,
                "instance_type": "type-b",
                "price_per_hour_cny": 17,
            },
        ],
    )

    result = compute_cloud_cost_trend(
        csv_path=str(csv_path),
        provider_config_path=str(_provider_config(tmp_path)),
        gpu_compute_config_path=str(_gpu_config(tmp_path)),
    )

    scopes = {(item["series_scope"]["instance_type"], item["series_scope"]["gpu_count"]) for item in result["series"]}
    assert scopes == {("type-a", 1), ("type-a", 2), ("type-b", 1)}
    assert len(result["series"]) == 3


def test_strict_source_url_missing_raises_and_compute_precision_is_output(tmp_path):
    csv_path = tmp_path / "cost.csv"
    _write_csv(csv_path, [{"date": "2023-01", "gpu": "A10", "price_per_hour_cny": 20}])

    with pytest.raises(ValueError, match="source_url missing"):
        compute_cloud_cost_trend(
            csv_path=str(csv_path),
            provider_config_path=str(_provider_config(tmp_path)),
            gpu_compute_config_path=str(_gpu_config(tmp_path)),
            strict_source_url=True,
        )

    result = compute_cloud_cost_trend(
        csv_path=str(csv_path),
        provider_config_path=str(_provider_config(tmp_path)),
        gpu_compute_config_path=str(_gpu_config(tmp_path)),
    )
    assert result["series"][0]["series_scope"]["compute_precision"] == "FP16_tensor_core_peak_dense"
    assert result["series"][0]["series_scope"]["compute_profile_id"] == "a10_fp16_tensor_core_peak_dense_125e12"
