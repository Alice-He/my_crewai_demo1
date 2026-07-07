"""CrewAI agent for collecting AWS public EC2 GPU prices through MCP."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from crewai import Agent, LLM, Task
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from ai_index_flow.integrations.aws_gpu_price import (
    EXPECTED_CURRENCY,
    EXPECTED_PRICE_UNIT,
    TARGET_OPERATING_SYSTEM,
    TARGET_SERVICE_CODE,
    TARGET_TENANCY,
    TARGET_TERM_TYPE,
    _collect_ondemand_price_dimensions,
    _parse_decimal_price,
)
from ai_index_flow.integrations.aws_pricing_mcp import (
    AWSProfileNotFoundError,
    MCPServerStartupError,
    VerificationError,
    build_aws_pricing_mcp_server_params,
    ensure_aws_profile_exists,
    ensure_mcp_dependencies_supported,
    ensure_uvx_available,
)

ALLOWED_AWS_PRICING_MCP_TOOLS = [
    "get_pricing",
    "get_pricing_service_codes",
    "get_pricing_service_attributes",
    "get_pricing_attribute_values",
    "get_price_list_urls",
]

DEFAULT_REGION = "us-east-1"
DEFAULT_INSTANCE_TYPE = "g5.xlarge"
DEFAULT_PRICING_MODEL = "on_demand"
SOURCE_NAME = "AWS Pricing MCP Server"


class AWSPublicPriceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    validation_status: Literal[
        "validated_unique_match",
        "ambiguous_match",
        "no_match",
        "invalid_price_record",
    ]
    provider: Literal["aws"]
    service_code: Literal["AmazonEC2"]
    region: str
    instance_type: str
    pricing_model: Literal["on_demand"]
    operating_system: Literal["Linux"]
    tenancy: Literal["Shared"]
    price_per_hour: float | None
    currency: Literal["USD"] | None
    price_unit: Literal["Hrs"] | None
    source_name: Literal["AWS Pricing MCP Server"]
    source_record_id: str | None
    retrieved_at: str


class AWSPricingAgentFailure(VerificationError):
    reason = "aws_pricing_agent_failed"
    fix = "Inspect the agent output and MCP tool responses, then retry."


class AgentOutputValidationError(AWSPricingAgentFailure):
    reason = "agent_output_invalid"
    fix = "Ensure the agent returns the required AWS public pricing JSON schema."


def skill_path() -> Path:
    return Path(__file__).resolve().parents[1] / "skills" / "aws-public-pricing"


def build_aws_pricing_collector_agent(tools: list[Any]) -> Agent:
    load_dotenv()
    return Agent(
        role="AWS Public Pricing Collector",
        goal="Fetch, validate, and standardize public AWS EC2 GPU On-Demand hourly price records.",
        backstory=(
            "You are a careful pricing data collector. You rely only on the AWS Pricing MCP "
            "Server tools provided to you, verify every required field, and never infer prices."
        ),
        tools=tools,
        skills=[skill_path()],
        llm=_build_agent_llm(),
        allow_delegation=False,
        verbose=False,
        max_iter=12,
        max_retry_limit=1,
    )


def build_aws_pricing_collection_task(
    agent: Agent,
    *,
    region: str,
    instance_type: str,
    observed_at: str,
    pricing_model: str,
    retrieved_at: str,
) -> Task:
    description = build_aws_pricing_task_prompt(
        region=region,
        instance_type=instance_type,
        observed_at=observed_at,
        pricing_model=pricing_model,
        retrieved_at=retrieved_at,
    )
    return Task(
        description=description,
        expected_output="A single strict JSON object matching the AWSPublicPriceRecord schema.",
        agent=agent,
        output_pydantic=AWSPublicPriceRecord,
    )


def build_aws_pricing_task_prompt(
    *,
    region: str,
    instance_type: str,
    observed_at: str,
    pricing_model: str,
    retrieved_at: str,
) -> str:
    return f"""
Collect one AWS EC2 GPU public price record.

Task inputs:
- service_code: AmazonEC2
- region: {region}
- instance_type: {instance_type}
- observed_at: {observed_at}
- pricing_model: {pricing_model}
- operating_system: Linux
- tenancy: Shared
- required currency: USD
- required price unit: Hrs
- retrieved_at: {retrieved_at}

Use only these MCP tools if needed:
{", ".join(ALLOWED_AWS_PRICING_MCP_TOOLS)}

Required workflow:
1. Inspect or rely on the get_pricing tool schema exposed to you; do not invent parameter names.
2. Use service/attribute tools to confirm AmazonEC2 has the required filter attributes and values.
3. Query get_pricing for the target EC2 instance, Linux, Shared tenancy, OnDemand pricing.
4. If multiple records are returned, compare their attributes and add deterministic filters such as
   capacitystatus=Used and preInstalledSw=NA only when supported by the returned candidates.
5. Return only the final JSON object. Use the exact retrieved_at value from this prompt.

The final JSON object must use exactly these keys and no source-field aliases:
validation_status, provider, service_code, region, instance_type, pricing_model,
operating_system, tenancy, price_per_hour, currency, price_unit, source_name,
source_record_id, retrieved_at.

Do not use `price_per_unit`, `unit`, `sku`, `location`, `observed_at`, or extra metadata keys
in the final answer. Map AWS `sku` to `source_record_id`, AWS price value to
`price_per_hour`, and AWS `unit` to `price_unit`.
""".strip()


def run_aws_pricing_agent(
    *,
    region: str = DEFAULT_REGION,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
    observed_at: str | None = None,
    pricing_model: str = DEFAULT_PRICING_MODEL,
) -> AWSPublicPriceRecord:
    ensure_uvx_available()
    ensure_mcp_dependencies_supported()
    ensure_aws_profile_exists()

    from crewai_tools import MCPServerAdapter

    adapter = None
    try:
        adapter = MCPServerAdapter(
            build_aws_pricing_mcp_server_params(),
            *ALLOWED_AWS_PRICING_MCP_TOOLS,
            connect_timeout=45,
        )
    except VerificationError:
        raise
    except Exception as exc:
        if _looks_like_missing_aws_profile(exc):
            raise AWSProfileNotFoundError(str(exc)) from exc
        raise MCPServerStartupError(str(exc)) from exc

    try:
        tools = list(adapter.tools)
        _assert_only_allowed_tools(tools)
        retrieved_at = _utc_now_iso()
        task = build_aws_pricing_collection_task(
            build_aws_pricing_collector_agent(tools),
            region=region,
            instance_type=instance_type,
            observed_at=observed_at or retrieved_at,
            pricing_model=pricing_model,
            retrieved_at=retrieved_at,
        )
        result = task.agent.kickoff(task.description)
        record = _record_from_raw_json(result.raw)
        if not isinstance(record, AWSPublicPriceRecord):
            raise AgentOutputValidationError("Agent did not return an AWSPublicPriceRecord.")
        validate_agent_price_record(record, region=region, instance_type=instance_type, retrieved_at=retrieved_at)
        return record
    finally:
        if adapter is not None:
            try:
                adapter.stop()
            except Exception:
                pass


def normalize_mcp_price_response(
    raw_result: dict[str, Any],
    *,
    region: str,
    instance_type: str,
    retrieved_at: str,
) -> AWSPublicPriceRecord:
    data = raw_result.get("data")
    base = {
        "provider": "aws",
        "service_code": TARGET_SERVICE_CODE,
        "region": region,
        "instance_type": instance_type,
        "pricing_model": DEFAULT_PRICING_MODEL,
        "operating_system": TARGET_OPERATING_SYSTEM,
        "tenancy": TARGET_TENANCY,
        "source_name": SOURCE_NAME,
        "retrieved_at": retrieved_at,
    }
    if not data:
        return AWSPublicPriceRecord(
            **base,
            validation_status="no_match",
            price_per_hour=None,
            currency=None,
            price_unit=None,
            source_record_id=None,
        )
    if not isinstance(data, list):
        return _invalid_record(base)
    if len(data) > 1:
        return AWSPublicPriceRecord(
            **base,
            validation_status="ambiguous_match",
            price_per_hour=None,
            currency=None,
            price_unit=None,
            source_record_id=None,
        )

    try:
        product_record = data[0]
        product = product_record["product"]
        attributes = product["attributes"]
        sku = product["sku"]
        if not sku:
            return _invalid_record(base)
        if attributes.get("instanceType") != instance_type:
            return _invalid_record(base)
        if attributes.get("regionCode") != region:
            return _invalid_record(base)
        if attributes.get("operatingSystem") != TARGET_OPERATING_SYSTEM:
            return _invalid_record(base)
        if attributes.get("tenancy") != TARGET_TENANCY:
            return _invalid_record(base)
        dimensions = [
            dimension
            for dimension in _collect_ondemand_price_dimensions(product_record)
            if dimension.get("unit") == EXPECTED_PRICE_UNIT
            and EXPECTED_CURRENCY in dimension.get("pricePerUnit", {})
        ]
        if len(dimensions) != 1:
            return _invalid_record(base)
        price_per_hour = float(_parse_decimal_price(dimensions[0]["pricePerUnit"][EXPECTED_CURRENCY]))
    except Exception:
        return _invalid_record(base)

    return AWSPublicPriceRecord(
        **base,
        validation_status="validated_unique_match",
        price_per_hour=price_per_hour,
        currency=EXPECTED_CURRENCY,
        price_unit=EXPECTED_PRICE_UNIT,
        source_record_id=sku,
    )


def validate_agent_price_record(
    record: AWSPublicPriceRecord,
    *,
    region: str,
    instance_type: str,
    retrieved_at: str,
) -> None:
    if record.validation_status != "validated_unique_match":
        raise AgentOutputValidationError(f"Agent returned {record.validation_status}.")
    expected = {
        "provider": "aws",
        "service_code": TARGET_SERVICE_CODE,
        "region": region,
        "instance_type": instance_type,
        "pricing_model": DEFAULT_PRICING_MODEL,
        "operating_system": TARGET_OPERATING_SYSTEM,
        "tenancy": TARGET_TENANCY,
        "currency": EXPECTED_CURRENCY,
        "price_unit": EXPECTED_PRICE_UNIT,
        "source_name": SOURCE_NAME,
        "retrieved_at": retrieved_at,
    }
    for field_name, expected_value in expected.items():
        if getattr(record, field_name) != expected_value:
            raise AgentOutputValidationError(
                f"Agent output field {field_name!r} expected {expected_value!r}, got {getattr(record, field_name)!r}."
            )
    if not record.source_record_id:
        raise AgentOutputValidationError("Agent output is missing source_record_id.")
    if record.price_per_hour is None or record.price_per_hour <= 0:
        raise AgentOutputValidationError("Agent output is missing a positive price_per_hour.")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.ERROR, force=True)
    logging.getLogger("mcp").setLevel(logging.ERROR)
    logging.getLogger("botocore").setLevel(logging.ERROR)

    try:
        record = run_aws_pricing_agent()
    except VerificationError as exc:
        print(
            json.dumps(
                {
                    "validation_status": "failed",
                    "failure_category": exc.reason,
                    "reason": str(exc),
                    "minimal_fix": exc.fix,
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    print(record.model_dump_json(indent=2))
    return 0


def _build_agent_llm() -> LLM:
    load_dotenv()
    model = os.getenv("AWS_PRICING_AGENT_MODEL", "deepseek/deepseek-chat")
    kwargs: dict[str, Any] = {"model": model, "temperature": 0}
    if model.startswith("deepseek/"):
        kwargs["api_key"] = os.getenv("DEEPSEEK_API_KEY")
        kwargs["base_url"] = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
    elif os.getenv("OPENAI_API_KEY"):
        kwargs["api_key"] = os.getenv("OPENAI_API_KEY")
    return LLM(**kwargs)


def _record_from_raw_json(raw: str) -> AWSPublicPriceRecord:
    raw = _extract_json_object(raw)
    try:
        return AWSPublicPriceRecord.model_validate_json(raw)
    except Exception:
        try:
            return _coerce_agent_json(json.loads(raw))
        except Exception as exc:
            raise AgentOutputValidationError("Agent raw output was not valid pricing JSON.") from exc


def _assert_only_allowed_tools(tools: list[Any]) -> None:
    names = [tool.name for tool in tools]
    if names != ALLOWED_AWS_PRICING_MCP_TOOLS:
        raise AgentOutputValidationError(f"Unexpected MCP tools mounted: {names}")


def _invalid_record(base: dict[str, Any]) -> AWSPublicPriceRecord:
    return AWSPublicPriceRecord(
        **base,
        validation_status="invalid_price_record",
        price_per_hour=None,
        currency=None,
        price_unit=None,
        source_record_id=None,
    )


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _extract_json_object(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _coerce_agent_json(payload: dict[str, Any]) -> AWSPublicPriceRecord:
    price = payload.get("price_per_hour", payload.get("price_per_unit"))
    source_record_id = payload.get("source_record_id", payload.get("sku"))
    price_unit = payload.get("price_unit", payload.get("unit"))
    validation_status = payload.get("validation_status", "validated_unique_match")
    if validation_status in {"validated", "unique_match", "success"}:
        validation_status = "validated_unique_match"
    normalized = {
        "validation_status": validation_status,
        "provider": str(payload.get("provider", "aws")).lower(),
        "service_code": payload.get("service_code"),
        "region": payload.get("region"),
        "instance_type": payload.get("instance_type"),
        "pricing_model": payload.get("pricing_model", "on_demand"),
        "operating_system": payload.get("operating_system"),
        "tenancy": payload.get("tenancy"),
        "price_per_hour": float(price) if price is not None else None,
        "currency": payload.get("currency"),
        "price_unit": price_unit,
        "source_name": SOURCE_NAME,
        "source_record_id": source_record_id,
        "retrieved_at": payload.get("retrieved_at"),
    }
    return AWSPublicPriceRecord.model_validate(normalized)


def _looks_like_missing_aws_profile(exc: Exception) -> bool:
    message = str(exc).lower()
    return "profile" in message and ("not found" in message or "could not be found" in message)


if __name__ == "__main__":
    raise SystemExit(main())
