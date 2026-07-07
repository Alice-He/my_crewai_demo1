---
name: aws-public-pricing
description: Collect and validate AWS public pricing records using the AWS Pricing MCP Server.
compatibility: crewai>=1.14.0, crewai-tools[mcp]
metadata:
  version: "1.0"
---

## AWS Public Pricing Rules

Use only the already-connected AWS Pricing MCP Server as the authoritative source for formal AWS prices.

Do not use search engine summaries, third-party websites, AWS web page scraping, memory, model knowledge, or guessed values as formal prices.

When collecting an EC2 GPU instance On-Demand hourly price, verify all of these fields against the MCP result:

- `service_code` is `AmazonEC2`.
- `instance_type` exactly matches the task input.
- `region` exactly matches the task input as an AWS region code.
- `operating_system` is `Linux`.
- `tenancy` is `Shared`.
- `pricing_model` / `term_type` is `OnDemand`.
- `price_unit` is `Hrs`.
- `currency` is `USD`.
- `source_record_id` contains the AWS SKU.

Before querying prices, inspect the available MCP schema or use the attribute discovery tools to confirm the valid filter fields and values.

For EC2 On-Demand Linux shared tenancy records:

- Start with filters for `instanceType`, `operatingSystem`, `tenancy`, and `termType`.
- If multiple candidate products are returned, analyze the product attribute differences.
- Add deterministic filters such as `capacitystatus = Used`, `preInstalledSw = NA`, or another AWS Pricing attribute only when the returned candidates justify it.
- Retry until there is exactly one valid product or no safe deterministic filter remains.

Validation status rules:

- Use `validated_unique_match` only when exactly one valid record remains and every required field is present.
- Use `ambiguous_match` if multiple plausible records remain after safe retry filters.
- Use `no_match` if no product matches the task input.
- Use `invalid_price_record` if any required field, SKU, hourly USD price, currency, or unit is missing or inconsistent.

Never guess price, SKU, region, instance configuration, or billing model.

Successful output must be only this JSON object shape:

```json
{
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
  "source_record_id": "AWS_SKU",
  "retrieved_at": "ISO-8601 UTC timestamp"
}
```
