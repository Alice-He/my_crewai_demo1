from ai_index_flow.integrations.aws_pricing_agent import (
    ALLOWED_AWS_PRICING_MCP_TOOLS,
    AWSPublicPriceRecord,
    build_aws_pricing_task_prompt,
    normalize_mcp_price_response,
    _record_from_raw_json,
)


def _valid_mcp_response() -> dict:
    return {
        "status": "success",
        "service_name": "AmazonEC2",
        "data": [
            {
                "product": {
                    "attributes": {
                        "instanceType": "g5.xlarge",
                        "regionCode": "us-east-1",
                        "operatingSystem": "Linux",
                        "tenancy": "Shared",
                    },
                    "sku": "79BRGEEZC6TARVWJ",
                },
                "terms": {
                    "OnDemand": {
                        "79BRGEEZC6TARVWJ.JRTCKXETXF": {
                            "priceDimensions": {
                                "79BRGEEZC6TARVWJ.JRTCKXETXF.6YS6EN2CT7": {
                                    "unit": "Hrs",
                                    "pricePerUnit": {"USD": "1.0060000000"},
                                }
                            }
                        }
                    }
                },
            }
        ],
    }


def test_agent_output_schema_accepts_success_record():
    record = AWSPublicPriceRecord(
        validation_status="validated_unique_match",
        provider="aws",
        service_code="AmazonEC2",
        region="us-east-1",
        instance_type="g5.xlarge",
        pricing_model="on_demand",
        operating_system="Linux",
        tenancy="Shared",
        price_per_hour=1.006,
        currency="USD",
        price_unit="Hrs",
        source_name="AWS Pricing MCP Server",
        source_record_id="79BRGEEZC6TARVWJ",
        retrieved_at="2026-07-08T00:00:00Z",
    )

    assert record.model_dump()["validation_status"] == "validated_unique_match"


def test_task_prompt_limits_agent_to_allowed_mcp_tools():
    prompt = build_aws_pricing_task_prompt(
        region="us-east-1",
        instance_type="g5.xlarge",
        observed_at="2026-07-08T00:00:00Z",
        pricing_model="on_demand",
        retrieved_at="2026-07-08T00:01:00Z",
    )

    for tool_name in ALLOWED_AWS_PRICING_MCP_TOOLS:
        assert tool_name in prompt
    assert "analyze_cdk_project" not in prompt
    assert "generate_cost_report" not in prompt


def test_normalize_mcp_price_response_valid_unique_match():
    record = normalize_mcp_price_response(
        _valid_mcp_response(),
        region="us-east-1",
        instance_type="g5.xlarge",
        retrieved_at="2026-07-08T00:00:00Z",
    )

    assert record.validation_status == "validated_unique_match"
    assert record.source_record_id == "79BRGEEZC6TARVWJ"
    assert record.price_per_hour == 1.006
    assert record.price_unit == "Hrs"


def test_normalize_mcp_price_response_no_match_for_empty_data():
    record = normalize_mcp_price_response(
        {"status": "success", "data": []},
        region="us-east-1",
        instance_type="g5.xlarge",
        retrieved_at="2026-07-08T00:00:00Z",
    )

    assert record.validation_status == "no_match"
    assert record.price_per_hour is None


def test_normalize_mcp_price_response_ambiguous_for_multiple_data():
    response = _valid_mcp_response()
    response["data"].append(response["data"][0])

    record = normalize_mcp_price_response(
        response,
        region="us-east-1",
        instance_type="g5.xlarge",
        retrieved_at="2026-07-08T00:00:00Z",
    )

    assert record.validation_status == "ambiguous_match"
    assert record.source_record_id is None


def test_normalize_mcp_price_response_invalid_for_missing_sku():
    response = _valid_mcp_response()
    del response["data"][0]["product"]["sku"]

    record = normalize_mcp_price_response(
        response,
        region="us-east-1",
        instance_type="g5.xlarge",
        retrieved_at="2026-07-08T00:00:00Z",
    )

    assert record.validation_status == "invalid_price_record"


def test_normalize_mcp_price_response_invalid_for_missing_hourly_price():
    response = _valid_mcp_response()
    dimension = response["data"][0]["terms"]["OnDemand"]["79BRGEEZC6TARVWJ.JRTCKXETXF"][
        "priceDimensions"
    ]["79BRGEEZC6TARVWJ.JRTCKXETXF.6YS6EN2CT7"]
    dimension["unit"] = "Quantity"

    record = normalize_mcp_price_response(
        response,
        region="us-east-1",
        instance_type="g5.xlarge",
        retrieved_at="2026-07-08T00:00:00Z",
    )

    assert record.validation_status == "invalid_price_record"


def test_agent_raw_json_aliases_are_standardized():
    raw = """
    ```json
    {
      "service_code": "AmazonEC2",
      "region": "us-east-1",
      "instance_type": "g5.xlarge",
      "operating_system": "Linux",
      "tenancy": "Shared",
      "pricing_model": "on_demand",
      "currency": "USD",
      "price_per_unit": "1.0060000000",
      "unit": "Hrs",
      "retrieved_at": "2026-07-08T00:00:00Z",
      "sku": "79BRGEEZC6TARVWJ"
    }
    ```
    """

    record = _record_from_raw_json(raw)

    assert record.validation_status == "validated_unique_match"
    assert record.price_per_hour == 1.006
    assert record.price_unit == "Hrs"
    assert record.source_record_id == "79BRGEEZC6TARVWJ"


def test_agent_semantic_status_and_source_aliases_are_standardized():
    raw = """
    {
      "validation_status": "validated",
      "provider": "AWS",
      "service_code": "AmazonEC2",
      "region": "us-east-1",
      "instance_type": "g5.xlarge",
      "pricing_model": "on_demand",
      "operating_system": "Linux",
      "tenancy": "Shared",
      "price_per_hour": 1.006,
      "currency": "USD",
      "price_unit": "Hrs",
      "source_name": "AWS Price List API",
      "source_record_id": "79BRGEEZC6TARVWJ",
      "retrieved_at": "2026-07-08T00:00:00Z"
    }
    """

    record = _record_from_raw_json(raw)

    assert record.validation_status == "validated_unique_match"
    assert record.provider == "aws"
    assert record.source_name == "AWS Pricing MCP Server"
