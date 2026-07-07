"""Local connectivity verification for the AWS Pricing MCP server."""

from __future__ import annotations

import configparser
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Iterable

AWS_PRICING_MCP_COMMAND = "uvx"
AWS_PRICING_MCP_ARGS = [
    "--from",
    "awslabs.aws-pricing-mcp-server@latest",
    "awslabs.aws-pricing-mcp-server.exe",
]
AWS_PRICING_MCP_ENV = {
    "FASTMCP_LOG_LEVEL": "ERROR",
    "AWS_PROFILE": "aws-pricing-mcp",
    "AWS_REGION": "us-east-1",
}


class VerificationError(RuntimeError):
    """Base error for local AWS Pricing MCP verification failures."""

    reason: str = "verification_failed"
    fix: str = "Review the error message and retry."


class UvxMissingError(VerificationError):
    reason = "uvx_not_found"
    fix = "Install uv and ensure uvx is available on PATH."


class IncompatibleMCPDependencyError(VerificationError):
    reason = "mcp_dependency_incompatible"
    fix = "Install compatible MCP dependencies, for example: uv add crewai-tools --extra mcp"


class MCPServerStartupError(VerificationError):
    reason = "mcp_server_startup_failed"
    fix = "Confirm uvx can download/run awslabs.aws-pricing-mcp-server and retry."


class AWSProfileNotFoundError(VerificationError):
    reason = "aws_profile_not_found"
    fix = "Create or select the aws-pricing-mcp AWS CLI profile, then retry."


class MCPToolListError(VerificationError):
    reason = "mcp_tool_list_unreadable"
    fix = "Confirm the MCP server starts successfully and exposes tools/list."


@dataclass(frozen=True)
class MCPToolSummary:
    name: str
    description: str


def build_aws_pricing_mcp_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build the environment passed to the local MCP server."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(AWS_PRICING_MCP_ENV)
    return env


def build_aws_pricing_mcp_server_params(base_env: dict[str, str] | None = None):
    """Build Windows stdio server parameters for AWS Labs AWS Pricing MCP."""
    try:
        from mcp import StdioServerParameters
    except Exception as exc:  # pragma: no cover - exercised by compatibility check
        raise IncompatibleMCPDependencyError("Unable to import StdioServerParameters from mcp.") from exc

    return StdioServerParameters(
        command=AWS_PRICING_MCP_COMMAND,
        args=list(AWS_PRICING_MCP_ARGS),
        env=build_aws_pricing_mcp_env(base_env),
    )


def get_dependency_versions() -> dict[str, str]:
    packages = ["crewai", "crewai-tools", "mcp"]
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def ensure_mcp_dependencies_supported() -> None:
    try:
        from crewai_tools import MCPServerAdapter  # noqa: F401
        from mcp import StdioServerParameters  # noqa: F401
        from crewai_tools.adapters import mcp_adapter
    except Exception as exc:
        raise IncompatibleMCPDependencyError(
            "Installed dependencies do not expose MCPServerAdapter and StdioServerParameters."
        ) from exc
    if not getattr(mcp_adapter, "MCP_AVAILABLE", False):
        raise IncompatibleMCPDependencyError(
            "MCPServerAdapter is present, but its MCP extra dependencies are incomplete."
        )


def ensure_uvx_available() -> None:
    if shutil.which(AWS_PRICING_MCP_COMMAND) is None:
        raise UvxMissingError("uvx was not found on PATH.")


def ensure_aws_profile_exists(profile_name: str = AWS_PRICING_MCP_ENV["AWS_PROFILE"]) -> None:
    if profile_name not in _aws_profile_names_from_local_config():
        raise AWSProfileNotFoundError(f"AWS profile '{profile_name}' was not found in local AWS config files.")


def verify_aws_pricing_mcp_tools() -> list[MCPToolSummary]:
    ensure_uvx_available()
    ensure_mcp_dependencies_supported()
    ensure_aws_profile_exists()

    from crewai_tools import MCPServerAdapter

    adapter = None
    try:
        params = build_aws_pricing_mcp_server_params()
        adapter = MCPServerAdapter(params, connect_timeout=45)
    except VerificationError:
        raise
    except Exception as exc:
        if _looks_like_missing_aws_profile(exc):
            raise AWSProfileNotFoundError(str(exc)) from exc
        raise MCPServerStartupError(str(exc)) from exc

    try:
        tools = list(adapter.tools)
        return [_summarize_tool(tool) for tool in tools]
    except Exception as exc:
        raise MCPToolListError(str(exc)) from exc
    finally:
        try:
            adapter.stop()
        except Exception:
            pass


def main() -> int:
    logging.getLogger("mcp").setLevel(logging.ERROR)
    versions = get_dependency_versions()
    print("Dependency versions:")
    for package in ["crewai", "crewai-tools", "mcp"]:
        print(f"- {package}: {versions[package]}")

    try:
        tools = verify_aws_pricing_mcp_tools()
    except VerificationError as exc:
        print(f"FAILED: {exc.reason}", file=sys.stderr)
        print(f"Reason: {exc}", file=sys.stderr)
        print(f"Minimal fix: {exc.fix}", file=sys.stderr)
        return 1

    print("AWS Pricing MCP tools:")
    for tool in tools:
        print(f"- {tool.name}: {tool.description}")
    return 0


def _summarize_tool(tool: object) -> MCPToolSummary:
    name = str(getattr(tool, "name", "")).strip() or "<unnamed>"
    description = str(getattr(tool, "description", "")).strip()
    return MCPToolSummary(name=name, description=_shorten(_extract_tool_description(description)))


def _extract_tool_description(description: str) -> str:
    marker = "Tool Description:"
    if marker in description:
        return description.split(marker, 1)[1].strip()
    return description


def _shorten(text: str, limit: int = 180) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 3].rstrip()}..."


def _aws_profile_names_from_local_config() -> set[str]:
    names: set[str] = set()
    for path in _aws_config_paths():
        parser = configparser.RawConfigParser()
        try:
            parser.read(path, encoding="utf-8")
        except configparser.Error:
            continue

        for section in parser.sections():
            if section.startswith("profile "):
                names.add(section.removeprefix("profile ").strip())
            else:
                names.add(section.strip())
    return names


def _aws_config_paths() -> Iterable[Path]:
    credentials_path = os.environ.get("AWS_SHARED_CREDENTIALS_FILE")
    config_path = os.environ.get("AWS_CONFIG_FILE")
    if credentials_path:
        yield Path(credentials_path).expanduser()
    else:
        yield Path.home() / ".aws" / "credentials"

    if config_path:
        yield Path(config_path).expanduser()
    else:
        yield Path.home() / ".aws" / "config"


def _looks_like_missing_aws_profile(exc: Exception) -> bool:
    message = str(exc).lower()
    return "profile" in message and ("not found" in message or "could not be found" in message)


if __name__ == "__main__":
    raise SystemExit(main())
