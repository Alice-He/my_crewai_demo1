import copy

import pytest

from ai_index_flow.integrations.aws_gpu_price import (
    EmptyPricingResultError,
    MultiplePricingResultsError,
    PriceValidationError,
    build_aws_gpu_price_query,
    extract_validated_gpu_price,
)


def _valid_response() -> dict:
    return {
        "status": "success",
        "service_name": "AmazonEC2",
        "data": [
            {
                "product": {
                    "productFamily": "Compute Instance",
                    "attributes": {
                        "instanceType": "g5.xlarge",
                        "regionCode": "us-east-1",
                        "location": "US East (N. Virginia)",
                        "operatingSystem": "Linux",
                        "tenancy": "Shared",
                        "preInstalledSw": "NA",
                        "capacitystatus": "Used",
                        "operation": "RunInstances",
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
                            },
                            "sku": "79BRGEEZC6TARVWJ",
                        }
                    }
                },
            }
        ],
    }


def test_build_aws_gpu_price_query_uses_confirmed_mcp_parameters():
    query = build_aws_gpu_price_query()

    assert query.service_code == "AmazonEC2"
    assert query.region == "us-east-1"
    assert {"Field": "instanceType", "Type": "TERM_MATCH", "Value": "g5.xlarge"} in query.filters
    assert {"Field": "operatingSystem", "Type": "TERM_MATCH", "Value": "Linux"} in query.filters
    assert {"Field": "tenancy", "Type": "TERM_MATCH", "Value": "Shared"} in query.filters
    assert {"Field": "termType", "Type": "TERM_MATCH", "Value": "OnDemand"} in query.filters
    assert {"Field": "capacitystatus", "Type": "TERM_MATCH", "Value": "Used"} in query.filters
    assert query.output_options["pricing_terms"] == ["OnDemand"]
    assert query.output_options["exclude_free_products"] is True
    assert query.max_allowed_characters == -1


def test_extract_validated_gpu_price_returns_expected_summary():
    result = extract_validated_gpu_price(_valid_response())

    assert result == {
        "validation_status": "validated_unique_match",
        "provider": "aws",
        "service_code": "AmazonEC2",
        "region": "us-east-1",
        "region_name": "US East (N. Virginia)",
        "instance_type": "g5.xlarge",
        "pricing_model": "on_demand",
        "operating_system": "Linux",
        "tenancy": "Shared",
        "price_per_hour": 1.006,
        "currency": "USD",
        "price_unit": "Hrs",
        "source_record_id": "79BRGEEZC6TARVWJ",
        "source_name": "AWS Pricing MCP Server",
    }


def test_extract_validated_gpu_price_rejects_empty_results():
    with pytest.raises(EmptyPricingResultError):
        extract_validated_gpu_price({"status": "success", "data": []})


def test_extract_validated_gpu_price_rejects_multiple_results():
    response = _valid_response()
    response["data"].append(copy.deepcopy(response["data"][0]))

    with pytest.raises(MultiplePricingResultsError):
        extract_validated_gpu_price(response)


def test_extract_validated_gpu_price_rejects_missing_hourly_price():
    response = _valid_response()
    dimension = next(
        iter(
            response["data"][0]["terms"]["OnDemand"]["79BRGEEZC6TARVWJ.JRTCKXETXF"][
                "priceDimensions"
            ].values()
        )
    )
    dimension["unit"] = "Quantity"

    with pytest.raises(PriceValidationError, match="No On-Demand Hrs price dimension"):
        extract_validated_gpu_price(response)


def test_extract_validated_gpu_price_rejects_missing_sku():
    response = _valid_response()
    del response["data"][0]["product"]["sku"]

    with pytest.raises(PriceValidationError, match="missing sku"):
        extract_validated_gpu_price(response)
