from pathlib import Path

from ai_index_flow.integrations.aws_historical_price import (
    AMBIGUOUS,
    INVALID,
    UNAVAILABLE,
    VALIDATED,
    build_historical_output,
    extract_historical_price_snapshot,
    parse_price_list_csv,
    select_price_list_url,
)


HEADER = [
    "SKU",
    "OfferTermCode",
    "RateCode",
    "TermType",
    "PriceDescription",
    "EffectiveDate",
    "StartingRange",
    "EndingRange",
    "Unit",
    "PricePerUnit",
    "Currency",
    "Location",
    "Instance Type",
    "Tenancy",
    "Operating System",
    "CapacityStatus",
    "Pre Installed S/W",
    "Region Code",
]


def _csv_lines(*data_rows: list[str]) -> list[str]:
    rows = [
        '"FormatVersion","v1.0"\n',
        '"Disclaimer","test"\n',
        '"Publication Date","2023-01-27T18:15:05Z"\n',
        '"Version","20230127181505"\n',
        '"OfferCode","AmazonEC2"\n',
        ",".join(f'"{item}"' for item in HEADER) + "\n",
    ]
    for row in data_rows:
        rows.append(",".join(f'"{item}"' for item in row) + "\n")
    return rows


def _valid_row(**overrides) -> list[str]:
    values = {
        "SKU": "79BRGEEZC6TARVWJ",
        "OfferTermCode": "JRTCKXETXF",
        "RateCode": "79BRGEEZC6TARVWJ.JRTCKXETXF.6YS6EN2CT7",
        "TermType": "OnDemand",
        "PriceDescription": "$1.006 per On Demand Linux g5.xlarge Instance Hour",
        "EffectiveDate": "2023-01-01",
        "StartingRange": "0",
        "EndingRange": "Inf",
        "Unit": "Hrs",
        "PricePerUnit": "1.0060000000",
        "Currency": "USD",
        "Location": "US East (N. Virginia)",
        "Instance Type": "g5.xlarge",
        "Tenancy": "Shared",
        "Operating System": "Linux",
        "CapacityStatus": "Used",
        "Pre Installed S/W": "NA",
        "Region Code": "us-east-1",
    }
    values.update(overrides)
    return [values[name] for name in HEADER]


def test_successful_historical_record_is_validated():
    rows, metadata = parse_price_list_csv(_csv_lines(_valid_row()))

    result = extract_historical_price_snapshot(
        rows,
        metadata=metadata,
        target_date="2023-01-01",
        retrieved_at="2026-07-08T00:00:00Z",
        source_url="https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20230127181505/us-east-1/index.csv",
    )

    assert result["validation_status"] == VALIDATED
    assert result["observed_at"] == "2023-01-27T18:15:05Z"
    assert result["price_per_hour"] == 1.006
    assert result["currency"] == "USD"
    assert result["price_unit"] == "Hrs"
    assert result["source_record_id"] == "79BRGEEZC6TARVWJ"
    assert result["source_url"].endswith("/index.csv")


def test_no_historical_version_available():
    result = select_price_list_url({"versions": []}, target_date="2023-01-01")

    assert result is None


def test_multiple_candidate_versions_selects_first_on_or_after_target_date():
    result = select_price_list_url(
        {
            "versions": [
                {
                    "csv": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20230127181505/us-east-1/index.csv"
                },
                {
                    "csv": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20230110120000/us-east-1/index.csv"
                },
                {
                    "csv": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20221231120000/us-east-1/index.csv"
                },
            ]
        },
        target_date="2023-01-01",
    )

    assert result["observed_at"] == "2023-01-10T12:00:00Z"


def test_current_version_before_target_is_not_used_as_historical_substitute():
    result = select_price_list_url(
        {
            "versions": [
                {
                    "csv": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20221231120000/us-east-1/index.csv"
                }
            ]
        },
        target_date="2023-01-01",
    )

    assert result is None


def test_multiple_matching_skus_are_ambiguous():
    rows, metadata = parse_price_list_csv(
        _csv_lines(_valid_row(), _valid_row(SKU="SECOND79BRGEEZC6"))
    )

    result = extract_historical_price_snapshot(
        rows,
        metadata=metadata,
        target_date="2023-01-01",
        retrieved_at="2026-07-08T00:00:00Z",
        source_url="https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20230127181505/us-east-1/index.csv",
    )

    assert result["validation_status"] == AMBIGUOUS


def test_empty_matching_rows_are_unavailable():
    rows, metadata = parse_price_list_csv(_csv_lines(_valid_row(**{"Instance Type": "g4dn.xlarge"})))

    result = extract_historical_price_snapshot(
        rows,
        metadata=metadata,
        target_date="2023-01-01",
        retrieved_at="2026-07-08T00:00:00Z",
        source_url="https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20230127181505/us-east-1/index.csv",
    )

    assert result["validation_status"] == UNAVAILABLE


def test_non_usd_and_non_hrs_are_not_target_rows():
    rows, metadata = parse_price_list_csv(
        _csv_lines(
            _valid_row(Currency="EUR"),
            _valid_row(Unit="Quantity"),
        )
    )

    result = extract_historical_price_snapshot(
        rows,
        metadata=metadata,
        target_date="2023-01-01",
        retrieved_at="2026-07-08T00:00:00Z",
        source_url="https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20230127181505/us-east-1/index.csv",
    )

    assert result["validation_status"] == UNAVAILABLE


def test_missing_source_url_is_invalid():
    rows, metadata = parse_price_list_csv(_csv_lines(_valid_row()))

    result = extract_historical_price_snapshot(
        rows,
        metadata=metadata,
        target_date="2023-01-01",
        retrieved_at="2026-07-08T00:00:00Z",
        source_url=None,
    )

    assert result["validation_status"] == INVALID


def test_output_wrapper_keeps_sampling_rule_and_snapshots():
    output = build_historical_output(
        {
            "2023": {
                "validation_status": VALIDATED,
                "target_date": "2023-01-01",
            }
        }
    )

    assert output["sampling_rule"] == "first_price_list_version_on_or_after_calendar_year_start"
    assert output["snapshots"]["2023"]["target_date"] == "2023-01-01"


def test_alibaba_output_file_is_not_modified_by_offline_helpers():
    path = Path("output/alibaba_cost_trend.json")
    before = path.read_bytes() if path.exists() else None

    build_historical_output({"2023": {"validation_status": UNAVAILABLE}})

    after = path.read_bytes() if path.exists() else None
    assert after == before
