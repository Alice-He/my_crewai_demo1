"""Verify one AWS EC2 GPU On-Demand price through AWS Pricing MCP."""

from __future__ import annotations

import ast
import json
import logging
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from ai_index_flow.integrations.aws_pricing_mcp import (
    AWSProfileNotFoundError,
    IncompatibleMCPDependencyError,
    MCPServerStartupError,
    VerificationError,
    build_aws_pricing_mcp_server_params,
    ensure_aws_profile_exists,
    ensure_mcp_dependencies_supported,
    ensure_uvx_available,
)

TARGET_SERVICE_CODE = "AmazonEC2"
TARGET_REGION = "us-east-1"
TARGET_LOCATION = "US East (N. Virginia)"
TARGET_INSTANCE_TYPE = "g5.xlarge"
TARGET_INSTANCE_TYPE_PATTERN = r"^g5\.xlarge$"
TARGET_OPERATING_SYSTEM = "Linux"
TARGET_TENANCY = "Shared"
TARGET_TERM_TYPE = "OnDemand"
TARGET_CAPACITY_STATUS = "Used"
TARGET_PRE_INSTALLED_SW = "NA"
EXPECTED_PRICE_UNIT = "Hrs"
EXPECTED_CURRENCY = "USD"

REQUIRED_EC2_ATTRIBUTES = {
    "instanceType",
    "operatingSystem",
    "tenancy",
    "regionCode",
    "location",
    "termType",
    "capacitystatus",
    "preInstalledSw",
}


class AWSGpuPriceVerificationError(VerificationError):
    reason = "aws_gpu_price_verification_failed"
    fix = "Inspect the AWS Pricing MCP response and retry."


class ToolSchemaError(AWSGpuPriceVerificationError):
    reason = "get_pricing_schema_incompatible"
    fix = "Use the get_pricing schema exposed by the installed AWS Pricing MCP Server."


class AttributeDiscoveryError(AWSGpuPriceVerificationError):
    reason = "ec2_attribute_discovery_failed"
    fix = "Confirm AmazonEC2 exposes the required Pricing API attributes through MCP."


class PriceQueryError(AWSGpuPriceVerificationError):
    reason = "aws_gpu_price_query_failed"
    fix = "Confirm AWS Pricing MCP get_pricing is reachable for AmazonEC2 in us-east-1."


class EmptyPricingResultError(AWSGpuPriceVerificationError):
    reason = "empty_pricing_result"
    fix = "Check the EC2 filters and whether g5.xlarge On-Demand Linux pricing exists in us-east-1."


class MultiplePricingResultsError(AWSGpuPriceVerificationError):
    reason = "multiple_pricing_results"
    fix = "Add deterministic filters until only one AWS pricing product remains."


class PriceValidationError(AWSGpuPriceVerificationError):
    reason = "price_validation_failed"
    fix = "Do not guess the price; inspect the returned AWS price dimensions and required fields."


@dataclass(frozen=True)
class PricingQuery:
    service_code: str
    region: str
    filters: list[dict[str, str]]
    output_options: dict[str, Any]
    max_allowed_characters: int = -1


def build_aws_gpu_price_query() -> PricingQuery:
    return PricingQuery(
        service_code=TARGET_SERVICE_CODE,
        region=TARGET_REGION,
        filters=[
            {"Field": "instanceType", "Type": "TERM_MATCH", "Value": TARGET_INSTANCE_TYPE},
            {"Field": "operatingSystem", "Type": "TERM_MATCH", "Value": TARGET_OPERATING_SYSTEM},
            {"Field": "tenancy", "Type": "TERM_MATCH", "Value": TARGET_TENANCY},
            {"Field": "termType", "Type": "TERM_MATCH", "Value": TARGET_TERM_TYPE},
            {"Field": "capacitystatus", "Type": "TERM_MATCH", "Value": TARGET_CAPACITY_STATUS},
            {"Field": "preInstalledSw", "Type": "TERM_MATCH", "Value": TARGET_PRE_INSTALLED_SW},
        ],
        output_options={
            "pricing_terms": [TARGET_TERM_TYPE],
            "product_attributes": [
                "instanceType",
                "regionCode",
                "location",
                "operatingSystem",
                "tenancy",
                "preInstalledSw",
                "capacitystatus",
                "operation",
            ],
            "exclude_free_products": True,
        },
    )


def verify_aws_gpu_price() -> dict[str, Any]:
    ensure_uvx_available()
    ensure_mcp_dependencies_supported()
    ensure_aws_profile_exists()

    from crewai_tools import MCPServerAdapter

    adapter = None
    try:
        adapter = MCPServerAdapter(build_aws_pricing_mcp_server_params(), connect_timeout=45)
    except VerificationError:
        raise
    except Exception as exc:
        if _looks_like_missing_aws_profile(exc):
            raise AWSProfileNotFoundError(str(exc)) from exc
        raise MCPServerStartupError(str(exc)) from exc

    try:
        tools = adapter.tools
        get_pricing_tool = tools["get_pricing"]
        assert_get_pricing_schema(get_pricing_tool)
        validate_required_ec2_attributes(tools["get_pricing_service_attributes"])
        validate_required_ec2_attribute_values(tools["get_pricing_attribute_values"])

        query = build_aws_gpu_price_query()
        raw_result = get_pricing_tool._run(
            service_code=query.service_code,
            region=query.region,
            filters=query.filters,
            output_options=query.output_options,
            max_allowed_characters=query.max_allowed_characters,
        )
        return extract_validated_gpu_price(raw_result)
    except AWSGpuPriceVerificationError:
        raise
    except Exception as exc:
        raise PriceQueryError(str(exc)) from exc
    finally:
        if adapter is not None:
            try:
                adapter.stop()
            except Exception:
                pass


def assert_get_pricing_schema(tool: object) -> None:
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is None or not hasattr(args_schema, "model_json_schema"):
        raise ToolSchemaError("get_pricing does not expose a Pydantic args_schema.")

    schema = args_schema.model_json_schema()
    properties = schema.get("properties", {})
    required_top_level = {"service_code", "region", "filters"}
    missing = required_top_level - set(properties)
    if missing:
        raise ToolSchemaError(f"get_pricing schema is missing parameters: {sorted(missing)}")

    filter_schema = schema.get("$defs", {}).get("FiltersOption0", {})
    filter_properties = filter_schema.get("properties", {})
    if not {"Field", "Type", "Value"} <= set(filter_properties):
        raise ToolSchemaError("get_pricing filters do not expose Field/Type/Value parameters.")

    region_description = str(properties["region"].get("description", ""))
    if TARGET_REGION not in region_description:
        raise ToolSchemaError("get_pricing region schema does not document AWS region-code format.")


def validate_required_ec2_attributes(tool: object) -> None:
    raw_result = tool._run(service_code=TARGET_SERVICE_CODE)
    attributes = _parse_string_list(raw_result)
    missing = REQUIRED_EC2_ATTRIBUTES - set(attributes)
    if missing:
        raise AttributeDiscoveryError(f"AmazonEC2 is missing required attributes: {sorted(missing)}")


def validate_required_ec2_attribute_values(tool: object) -> None:
    raw_result = tool._run(
        service_code=TARGET_SERVICE_CODE,
        attribute_names=[
            "regionCode",
            "instanceType",
            "operatingSystem",
            "tenancy",
            "termType",
            "capacitystatus",
            "preInstalledSw",
        ],
        filters={"instanceType": TARGET_INSTANCE_TYPE_PATTERN},
    )
    values = _parse_json_object(raw_result, AttributeDiscoveryError)
    required_values = {
        "regionCode": TARGET_REGION,
        "instanceType": TARGET_INSTANCE_TYPE,
        "operatingSystem": TARGET_OPERATING_SYSTEM,
        "tenancy": TARGET_TENANCY,
        "termType": TARGET_TERM_TYPE,
        "capacitystatus": TARGET_CAPACITY_STATUS,
        "preInstalledSw": TARGET_PRE_INSTALLED_SW,
    }
    for attribute_name, expected_value in required_values.items():
        if expected_value not in values.get(attribute_name, []):
            raise AttributeDiscoveryError(
                f"AmazonEC2 attribute '{attribute_name}' does not include '{expected_value}'."
            )


def extract_validated_gpu_price(raw_result: str | dict[str, Any]) -> dict[str, Any]:
    payload = _parse_json_object(raw_result, PriceValidationError)
    data = payload.get("data")
    if not data:
        raise EmptyPricingResultError("AWS Pricing MCP returned no pricing data.")
    if not isinstance(data, list):
        raise PriceValidationError("AWS Pricing MCP returned a non-list data field.")
    if len(data) > 1:
        raise MultiplePricingResultsError(f"AWS Pricing MCP returned {len(data)} pricing products.")

    product_record = data[0]
    product = product_record.get("product", {})
    attributes = product.get("attributes", {})
    sku = product.get("sku")
    if not sku:
        raise PriceValidationError("AWS pricing product is missing sku.")

    _assert_equal(attributes.get("instanceType"), TARGET_INSTANCE_TYPE, "instanceType")
    _assert_equal(attributes.get("regionCode"), TARGET_REGION, "regionCode")
    _assert_equal(attributes.get("location"), TARGET_LOCATION, "location")
    _assert_equal(attributes.get("operatingSystem"), TARGET_OPERATING_SYSTEM, "operatingSystem")
    _assert_equal(attributes.get("tenancy"), TARGET_TENANCY, "tenancy")

    price_dimensions = _collect_ondemand_price_dimensions(product_record)
    valid_dimensions = [
        dimension
        for dimension in price_dimensions
        if dimension.get("unit") == EXPECTED_PRICE_UNIT
        and EXPECTED_CURRENCY in dimension.get("pricePerUnit", {})
    ]
    if not valid_dimensions:
        raise PriceValidationError("No On-Demand Hrs price dimension with USD was found.")
    if len(valid_dimensions) > 1:
        raise PriceValidationError(f"Found {len(valid_dimensions)} valid hourly USD price dimensions.")

    dimension = valid_dimensions[0]
    price_per_hour = _parse_decimal_price(dimension["pricePerUnit"][EXPECTED_CURRENCY])

    return {
        "validation_status": "validated_unique_match",
        "provider": "aws",
        "service_code": TARGET_SERVICE_CODE,
        "region": TARGET_REGION,
        "region_name": attributes.get("location"),
        "instance_type": TARGET_INSTANCE_TYPE,
        "pricing_model": "on_demand",
        "operating_system": TARGET_OPERATING_SYSTEM,
        "tenancy": TARGET_TENANCY,
        "price_per_hour": float(price_per_hour),
        "currency": EXPECTED_CURRENCY,
        "price_unit": EXPECTED_PRICE_UNIT,
        "source_record_id": sku,
        "source_name": "AWS Pricing MCP Server",
    }


def main() -> int:
    logging.basicConfig(level=logging.ERROR, force=True)
    logging.getLogger("mcp").setLevel(logging.ERROR)
    logging.getLogger("botocore").setLevel(logging.ERROR)

    try:
        result = verify_aws_gpu_price()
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

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _collect_ondemand_price_dimensions(product_record: dict[str, Any]) -> list[dict[str, Any]]:
    terms = product_record.get("terms", {})
    ondemand_terms = terms.get(TARGET_TERM_TYPE)
    if not isinstance(ondemand_terms, dict):
        raise PriceValidationError("AWS pricing record is missing OnDemand terms.")

    dimensions: list[dict[str, Any]] = []
    for term in ondemand_terms.values():
        if not isinstance(term, dict):
            continue
        for dimension in term.get("priceDimensions", {}).values():
            if isinstance(dimension, dict):
                dimensions.append(dimension)
    return dimensions


def _parse_decimal_price(value: Any) -> Decimal:
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise PriceValidationError(f"Invalid USD price value: {value}") from exc
    if price <= 0:
        raise PriceValidationError(f"USD hourly price must be positive, got {value}.")
    return price


def _parse_json_object(raw_result: str | dict[str, Any], error_type: type[AWSGpuPriceVerificationError]) -> dict[str, Any]:
    if isinstance(raw_result, dict):
        return raw_result
    try:
        payload = json.loads(raw_result)
    except json.JSONDecodeError as exc:
        raise error_type("MCP response was not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise error_type("MCP response JSON was not an object.")
    return payload


def _parse_string_list(raw_result: Any) -> list[str]:
    if isinstance(raw_result, list):
        return [str(item) for item in raw_result]
    try:
        values = ast.literal_eval(str(raw_result))
    except (SyntaxError, ValueError) as exc:
        raise AttributeDiscoveryError("Attribute discovery response was not a list.") from exc
    if not isinstance(values, list):
        raise AttributeDiscoveryError("Attribute discovery response was not a list.")
    return [str(item) for item in values]


def _assert_equal(actual: Any, expected: str, field_name: str) -> None:
    if actual != expected:
        raise PriceValidationError(f"Expected {field_name}={expected!r}, got {actual!r}.")


def _looks_like_missing_aws_profile(exc: Exception) -> bool:
    message = str(exc).lower()
    return "profile" in message and ("not found" in message or "could not be found" in message)


if __name__ == "__main__":
    raise SystemExit(main())
