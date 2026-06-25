"""通用云算力成本工具。

该模块把云厂商小时价格、GPU 数量和配置化理论峰值算力转换为
USD_per_1e18_FLOPs。计算必须保持确定性，LLM 只负责调用工具和呈现结果。

公式:
total_flops_per_hour = gpu_count * peak_flops_per_second * 3600
price_per_hour_usd = price_per_hour / fx.rate
cost_per_1e18_flops = (price_per_hour_usd / total_flops_per_hour) * 1e18
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Type

import pandas as pd
import yaml
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)

METRIC_UNIT = "USD_per_1e18_FLOPs"
AGGREGATION_METHOD = "annual_snapshot_arithmetic_mean"
SECONDS_PER_HOUR = 3600
NORMALIZATION_FLOPS = 1e18

SERIES_SCOPE_FIELDS = [
    "provider",
    "region",
    "instance_type",
    "gpu_model",
    "gpu_count",
    "compute_profile_id",
    "compute_precision",
    "pricing_model",
]


class CloudCostInput(BaseModel):
    """CrewAI tool 输入；路径显式传入，便于未来 AWS/Azure 复用同一工具。"""

    csv_path: str = Field(..., description="云厂商 GPU 小时价格 CSV。")
    provider_config_path: str = Field(..., description="provider 元数据 YAML。")
    gpu_compute_config_path: str = Field(..., description="GPU 理论算力配置 YAML。")
    provider_id: str = Field(default="alibaba_cloud", description="当前 CSV 对应的 provider。")
    include_audit: bool = Field(default=False, description="是否返回逐条审计链路。")
    strict_source_url: bool = Field(default=False, description="生产模式下缺少 source_url 是否报错。")


def _load_yaml(path: str) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def _get_provider_config(path: str, provider_id: str) -> dict[str, Any]:
    providers = _load_yaml(path).get("providers")
    if not isinstance(providers, dict) or provider_id not in providers:
        raise ValueError(f"Provider config not found: {provider_id}")

    config = dict(providers[provider_id])
    required = [
        "region",
        "pricing_model",
        "default_gpu_count",
        "source_name",
        "source_url",
        "pricing_basis",
        "fx",
    ]
    missing = [field for field in required if field not in config]
    if missing:
        raise ValueError(f"Provider config missing required field(s): {', '.join(missing)}")

    fx = config["fx"]
    if not isinstance(fx, dict):
        raise ValueError("Provider config field fx must be a mapping")
    required_fx = ["source_currency", "target_currency", "quote_convention", "rate", "method", "reference"]
    missing_fx = [field for field in required_fx if field not in fx]
    if missing_fx:
        raise ValueError(f"Provider config fx missing required field(s): {', '.join(missing_fx)}")

    exchange_rate = float(fx["rate"])
    if exchange_rate <= 0:
        raise ValueError("fx.rate must be greater than zero")

    return config


def _get_gpu_profiles(path: str) -> dict[str, dict[str, Any]]:
    profiles = _load_yaml(path).get("gpu_profiles")
    if not isinstance(profiles, dict):
        raise ValueError("gpu_profiles config must be a mapping")

    normalized: dict[str, dict[str, Any]] = {}
    required = [
        "gpu_model",
        "compute_profile_id",
        "peak_flops_per_second",
        "compute_precision",
        "performance_source",
        "source_note",
        "theoretical_or_measured",
    ]
    for key, value in profiles.items():
        if not isinstance(value, dict):
            raise ValueError(f"GPU profile must be a mapping: {key}")
        missing = [field for field in required if field not in value]
        if missing:
            raise ValueError(f"GPU profile {key} missing required field(s): {', '.join(missing)}")
        profile = dict(value)
        profile["peak_flops_per_second"] = float(profile["peak_flops_per_second"])
        normalized[str(profile["gpu_model"])] = profile
    return normalized


def _read_price(row: dict[str, Any], provider_config: dict[str, Any]) -> tuple[float, str]:
    source_currency = str(provider_config["fx"]["source_currency"]).upper()
    currency = str(row.get("currency") or source_currency).upper()
    if currency != source_currency:
        raise ValueError(f"Unsupported currency for provider config: {currency}")

    currency_column = f"price_per_hour_{currency.lower()}"
    if "price_per_hour" in row and pd.notna(row["price_per_hour"]):
        return float(row["price_per_hour"]), currency
    if currency_column in row and pd.notna(row[currency_column]):
        return float(row[currency_column]), currency

    raise ValueError(f"Missing required price field: price_per_hour or {currency_column}")


def _has_value(row: dict[str, Any], field: str) -> bool:
    return field in row and pd.notna(row[field]) and str(row[field]).strip() != ""


def _value_with_source(
    row: dict[str, Any],
    csv_field: str,
    default_value: Any,
    source_label: str = "yaml_default",
) -> tuple[Any, str]:
    if _has_value(row, csv_field):
        return row[csv_field], "csv"
    return default_value, source_label


def _source_url_with_source(
    row: dict[str, Any],
    provider_config: dict[str, Any],
    strict_source_url: bool,
    row_index: int,
) -> tuple[str | None, str]:
    value, source = _value_with_source(row, "source_url", provider_config["source_url"])
    source_url = None if value is None or str(value).strip() == "" else str(value)
    if source_url is None:
        message = f"source_url missing for row {row_index}; production mode should provide official pricing URL or API address"
        if strict_source_url:
            raise ValueError(message)
        logger.warning(message)
    return source_url, source


def _runtime_retrieved_at() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _coverage_status(observation_count: int) -> str:
    if observation_count == 1:
        return "single_snapshot"
    return "partial_snapshot_coverage"


def _series_key(scope: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(scope[field] for field in SERIES_SCOPE_FIELDS)


def compute_single_record_cost(
    price_per_hour: float,
    gpu_count: int,
    peak_flops_per_second: float,
    fx_rate: float | None = None,
    exchange_rate_to_usd: float | None = None,
) -> dict[str, float]:
    """单条记录公式拆分；测试直接覆盖该函数以锁定单位换算链路。"""

    rate = fx_rate if fx_rate is not None else exchange_rate_to_usd
    if rate is None:
        raise ValueError("fx_rate is required")

    # 先换算 USD，保证后续成本计算不混用源币种。
    price_per_hour_usd = price_per_hour / rate

    # GPU 数量进入总算力，未来多 GPU 实例不需要改公式。
    total_peak_flops_per_second = gpu_count * peak_flops_per_second

    # 小时报价必须匹配每小时理论 FLOPs。
    total_flops_per_hour = total_peak_flops_per_second * SECONDS_PER_HOUR

    # 单 FLOP 成本是最终标准化指标的基础单位。
    cost_per_flop = price_per_hour_usd / total_flops_per_hour

    # 标准化到 1e18 FLOPs，便于跨云、跨 GPU 对比。
    cost_per_1e18_flops = cost_per_flop * NORMALIZATION_FLOPS

    return {
        "price_per_hour_usd": price_per_hour_usd,
        "total_flops_per_hour": total_flops_per_hour,
        "cost_per_flop": cost_per_flop,
        "cost_per_1e18_flops": cost_per_1e18_flops,
    }


def compute_cloud_cost_trend(
    csv_path: str,
    provider_config_path: str,
    gpu_compute_config_path: str,
    provider_id: str = "alibaba_cloud",
    include_audit: bool = False,
    strict_source_url: bool = False,
) -> dict[str, Any]:
    """读取统一成本数据并输出正式 Cloud Cost schema。"""

    input_path = Path(csv_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Cloud cost CSV not found: {csv_path}")

    provider_config = _get_provider_config(provider_config_path, provider_id)
    gpu_profiles = _get_gpu_profiles(gpu_compute_config_path)
    data = pd.read_csv(input_path)

    if "date" not in data.columns:
        raise ValueError("Cost CSV missing required field: date")
    if "gpu" not in data.columns and "gpu_model" not in data.columns:
        raise ValueError("Cost CSV missing required field: gpu or gpu_model")

    series_records: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    audit_records: list[dict[str, Any]] = []

    for row_index, raw_record in enumerate(data.to_dict(orient="records"), start=1):
        observed_value = raw_record["observed_at"] if _has_value(raw_record, "observed_at") else raw_record["date"]
        date = pd.to_datetime(observed_value, format="%Y-%m")
        observed_at = date.strftime("%Y-%m")
        year = str(date.year)

        # 旧 CSV 使用 gpu，新数据可直接使用 gpu_model。
        gpu_model = str(raw_record.get("gpu_model") or raw_record.get("gpu"))
        if gpu_model not in gpu_profiles:
            raise ValueError(f"GPU profile not configured: {gpu_model}")
        gpu_profile = gpu_profiles[gpu_model]

        # 缺省元数据来自 provider 配置，保证旧 CSV 可升级到统一模型。
        provider_value, provider_source = _value_with_source(raw_record, "provider", provider_id, "tool_default")
        region_value, region_source = _value_with_source(raw_record, "region", provider_config["region"])
        instance_value, instance_source = _value_with_source(
            raw_record,
            "instance_type",
            provider_config.get("default_instance_type", "unknown"),
        )
        gpu_count_value, gpu_count_source = _value_with_source(
            raw_record,
            "gpu_count",
            provider_config["default_gpu_count"],
        )
        pricing_model_value, pricing_model_source = _value_with_source(
            raw_record,
            "pricing_model",
            provider_config["pricing_model"],
        )
        source_url, source_url_source = _source_url_with_source(
            raw_record,
            provider_config,
            strict_source_url,
            row_index,
        )
        source_record_id = str(raw_record["source_record_id"]) if _has_value(raw_record, "source_record_id") else None
        source_record_id_source = "csv" if source_record_id is not None else "null"
        if _has_value(raw_record, "retrieved_at"):
            retrieved_at = str(raw_record["retrieved_at"])
            retrieved_at_source = "csv"
        else:
            retrieved_at = None
            retrieved_at_source = "null"
        processed_at = _runtime_retrieved_at()
        processed_at_source = "runtime_generated"

        provider = str(provider_value)
        region = str(region_value)
        instance_type = str(instance_value)
        gpu_count = int(gpu_count_value)
        pricing_model = str(pricing_model_value)

        price_per_hour, currency = _read_price(raw_record, provider_config)
        fx_config = provider_config["fx"]
        fx = {
            "source_currency": str(fx_config["source_currency"]),
            "target_currency": str(fx_config["target_currency"]),
            "quote_convention": str(fx_config["quote_convention"]),
            "rate": float(fx_config["rate"]),
            "method": str(fx_config["method"]),
            "reference": str(fx_config["reference"]),
        }
        peak_flops_per_second = float(gpu_profile["peak_flops_per_second"])
        calculation = compute_single_record_cost(
            price_per_hour=price_per_hour,
            fx_rate=fx["rate"],
            gpu_count=gpu_count,
            peak_flops_per_second=peak_flops_per_second,
        )

        total_flops_per_hour = calculation["total_flops_per_hour"]
        if not 1e17 <= total_flops_per_hour <= 1e19:
            logger.warning(
                "FLOPs/hour sanity check failed for row %s: total_flops_per_hour=%s",
                row_index,
                total_flops_per_hour,
            )

        scope = {
            "provider": provider,
            "region": region,
            "instance_type": instance_type,
            "gpu_model": gpu_model,
            "gpu_count": gpu_count,
            "compute_profile_id": str(gpu_profile["compute_profile_id"]),
            "compute_precision": str(gpu_profile["compute_precision"]),
            "pricing_model": pricing_model,
        }
        field_sources = {
            "provider": provider_source,
            "region": region_source,
            "instance_type": instance_source,
            "gpu_model": "csv",
            "gpu_count": gpu_count_source,
            "pricing_model": pricing_model_source,
            "source_url": source_url_source,
            "source_record_id": source_record_id_source,
            "retrieved_at": retrieved_at_source,
            "processed_at": processed_at_source,
            "observed_at": "csv_observed_at" if _has_value(raw_record, "observed_at") else "csv_date",
            "currency": "csv" if _has_value(raw_record, "currency") else "yaml_default",
            "fx": "yaml_config",
            "compute_profile_id": "gpu_compute_profiles_yaml",
            "compute_precision": "gpu_compute_profiles_yaml",
        }
        source_summary = {
            "input_file": str(input_path).replace("\\", "/"),
            "source_name": str(provider_config["source_name"]),
            "source_url": source_url,
            "source_record_id": source_record_id,
            "currency": currency,
            "fx": fx,
            "pricing_basis": str(provider_config["pricing_basis"]),
        }

        record = {
            "year": year,
            "observed_at": observed_at,
            "retrieved_at": retrieved_at,
            "processed_at": processed_at,
            "series_scope": scope,
            "source_summary": source_summary,
            "field_sources": field_sources,
            "value": calculation["cost_per_1e18_flops"],
        }
        series_records[_series_key(scope)].append(record)

        logger.debug(
            "cloud cost row=%s price=%s currency=%s price_usd=%s gpu_count=%s "
            "peak_flops_per_second=%s total_flops_per_hour=%s cost_per_1e18_flops=%s",
            row_index,
            price_per_hour,
            currency,
            calculation["price_per_hour_usd"],
            gpu_count,
            peak_flops_per_second,
            total_flops_per_hour,
            calculation["cost_per_1e18_flops"],
        )

        if include_audit:
            audit_records.append(
                {
                    "row_index": row_index,
                    "observed_at": observed_at,
                    "retrieved_at": retrieved_at,
                    "retrieved_at_source": retrieved_at_source,
                    "processed_at": processed_at,
                    "processed_at_source": processed_at_source,
                    "raw_price_per_hour": price_per_hour,
                    "source_currency": currency,
                    "fx": fx,
                    "price_per_hour_usd": calculation["price_per_hour_usd"],
                    "gpu_count": gpu_count,
                    "peak_flops_per_second": peak_flops_per_second,
                    "total_flops_per_hour": total_flops_per_hour,
                    "cost_per_1e18_flops": calculation["cost_per_1e18_flops"],
                    "source_url": source_url,
                    "source_record_id": source_record_id,
                    "field_sources": field_sources,
                    "validation": {
                        "gpu_profile_configured": True,
                        "currency_matches_provider": True,
                        "flops_per_hour_in_expected_range": 1e17 <= total_flops_per_hour <= 1e19,
                    },
                }
            )

    series = []
    for records in series_records.values():
        records = sorted(records, key=lambda item: item["observed_at"])
        scope = records[0]["series_scope"]
        source_summary = records[0]["source_summary"]
        field_sources = records[0]["field_sources"]
        data_quality_warnings: list[str] = []
        if scope["instance_type"] == "unknown":
            data_quality_warnings.append(
                "instance_type is unknown; this series is suitable for Alibaba A10 longitudinal tracking only, not strict cross-cloud comparison."
            )
        data_quality = {
            "status": "prototype_incomplete_metadata" if data_quality_warnings else "ok",
            "warnings": data_quality_warnings,
        }
        yearly_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            yearly_records[record["year"]].append(record)

        time_series: dict[str, dict[str, Any]] = {}
        for year, year_records in sorted(yearly_records.items()):
            values = [record["value"] for record in year_records]
            observed_dates = [record["observed_at"] for record in year_records]
            retrieved_at_values = [record["retrieved_at"] for record in year_records]
            processed_at_values = [record["processed_at"] for record in year_records]
            observation_count = len(values)
            time_series[year] = {
                "value": float(sum(values) / observation_count),
                "unit": METRIC_UNIT,
                "observation_count": observation_count,
                "observed_dates": observed_dates,
                "retrieved_at": retrieved_at_values,
                "processed_at": processed_at_values,
                "aggregation_method": AGGREGATION_METHOD,
                "coverage_status": _coverage_status(observation_count),
            }

        series.append(
            {
                "series_scope": scope,
                "source_summary": source_summary,
                "field_sources": field_sources,
                "data_quality": data_quality,
                "time_series": time_series,
            }
        )

    result: dict[str, Any] = {
        "schema_version": "1.1",
        "module": "cloud_cost_crew",
        "metric": {
            "id": "theoretical_unit_compute_rental_cost",
            "name_zh": "理论单位算力租赁成本",
            "definition": "基于云厂商公开实例小时报价、GPU数量及配置化峰值理论算力计算的标准化单位算力租赁成本。",
            "unit": METRIC_UNIT,
            "formula": "(price_per_hour_usd / (gpu_count * peak_flops_per_second * 3600)) * 1e18",
            "limitations": [
                "该指标基于峰值理论算力，不代表实际训练吞吐。",
                "该指标未纳入存储、网络、CPU、调度等待、GPU利用率、框架效率等额外成本。",
                "跨云比较时必须保证计算口径、GPU配置、计费模式和地区范围可追溯。",
            ],
        },
        "series": sorted(series, key=lambda item: tuple(str(item["series_scope"][field]) for field in SERIES_SCOPE_FIELDS)),
    }

    if include_audit:
        result["audit"] = audit_records

    return result


class CloudCostTool(BaseTool):
    """CrewAI 工具封装；让 agent 调用确定性计算而不是自行推理。"""

    name: str = "compute_cloud_cost_trend"
    description: str = "Computes standardized theoretical cloud GPU rental cost time series."
    args_schema: Type[BaseModel] = CloudCostInput

    def _run(
        self,
        csv_path: str,
        provider_config_path: str,
        gpu_compute_config_path: str,
        provider_id: str = "alibaba_cloud",
        include_audit: bool = False,
        strict_source_url: bool = False,
    ) -> str:
        result = compute_cloud_cost_trend(
            csv_path=csv_path,
            provider_config_path=provider_config_path,
            gpu_compute_config_path=gpu_compute_config_path,
            provider_id=provider_id,
            include_audit=include_audit,
            strict_source_url=strict_source_url,
        )
        return json.dumps(result, ensure_ascii=False, indent=2)
