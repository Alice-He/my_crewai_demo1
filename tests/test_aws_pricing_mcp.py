from ai_index_flow.integrations.aws_pricing_mcp import (
    AWS_PRICING_MCP_ARGS,
    AWS_PRICING_MCP_COMMAND,
    AWS_PRICING_MCP_ENV,
    build_aws_pricing_mcp_env,
    build_aws_pricing_mcp_server_params,
)


def test_aws_pricing_mcp_env_overrides_required_values():
    env = build_aws_pricing_mcp_env(
        {
            "AWS_PROFILE": "other-profile",
            "AWS_REGION": "cn-north-1",
            "PATH": "C:\\Tools",
        }
    )

    assert env["FASTMCP_LOG_LEVEL"] == "ERROR"
    assert env["AWS_PROFILE"] == "aws-pricing-mcp"
    assert env["AWS_REGION"] == "us-east-1"
    assert env["PATH"] == "C:\\Tools"
    assert AWS_PRICING_MCP_ENV.items() <= env.items()


def test_aws_pricing_mcp_windows_stdio_server_params():
    params = build_aws_pricing_mcp_server_params({"PATH": "C:\\Tools"})

    assert params.command == AWS_PRICING_MCP_COMMAND
    assert params.command == "uvx"
    assert params.args == AWS_PRICING_MCP_ARGS
    assert params.args == [
        "--from",
        "awslabs.aws-pricing-mcp-server@latest",
        "awslabs.aws-pricing-mcp-server.exe",
    ]
    assert params.env["FASTMCP_LOG_LEVEL"] == "ERROR"
    assert params.env["AWS_PROFILE"] == "aws-pricing-mcp"
    assert params.env["AWS_REGION"] == "us-east-1"
    assert params.env["PATH"] == "C:\\Tools"
