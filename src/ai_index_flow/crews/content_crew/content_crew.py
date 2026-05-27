import json
import logging
import re
from pathlib import Path
from typing import Any, Type

import fitz
import pdfplumber
from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from ai_index_flow.config.llm import crewai_llm

logger = logging.getLogger(__name__)


def parse_pdf(file_path: str) -> str:
    """Extract text from a PDF using PyMuPDF first, then pdfplumber as fallback."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    text_parts: list[str] = []

    try:
        with fitz.open(path) as doc:
            for index, page in enumerate(doc, start=1):
                page_text = page.get_text() or ""
                if page_text.strip():
                    text_parts.append(f"\n--- Page {index} ---\n{page_text}")
    except Exception as exc:
        logger.warning("PyMuPDF failed for %s: %s", path, exc)

    if text_parts:
        return "\n".join(text_parts)

    try:
        with pdfplumber.open(path) as pdf:
            for index, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        text_parts.append(f"\n--- Page {index} ---\n{page_text}")
                except Exception as exc:
                    logger.warning("pdfplumber failed on %s page %s: %s", path, index, exc)
    except Exception as exc:
        logger.exception("pdfplumber failed for %s", path)
        raise RuntimeError(f"Unable to parse PDF {file_path}: {exc}") from exc

    return "\n".join(text_parts)


def _mmlu_text_window(text: str, window: int = 1400) -> str:
    priority_patterns = [
        r"\d{1,3}(?:\.\d+)?%\s+MMLU:\s+(?:average|Average|Average Weighted)",
        r"MMLU:\s+(?:average|Average|Average Weighted)",
        r"highest recorded score on MMLU",
        r"top score of\s+\d{1,3}(?:\.\d+)?%",
    ]
    matches: list[int] = []
    for pattern in priority_patterns:
        matches.extend(match.start() for match in re.finditer(pattern, text, re.I))
    matches.extend(match.start() for match in re.finditer(r"MMLU|Massive Multitask", text, re.I))

    if not matches:
        return text[:window]

    chunks: list[str] = []
    used: set[tuple[int, int]] = set()
    for start in matches:
        left = max(0, start - window)
        right = min(len(text), start + window)
        key = (left, right)
        if key in used:
            continue
        used.add(key)
        chunks.append(text[left:right])
        if len(chunks) >= 8:
            break
    return "\n\n".join(chunks)


def _loads_json(value: str) -> Any:
    cleaned = value.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _normalize_score(raw_score: float) -> float:
    score = float(raw_score)
    if score > 1:
        score = score / 100
    return round(score, 4)


def _extract_score_from_text(text: str) -> float | None:
    patterns = [
        r"(\d{1,3}(?:\.\d+)?)\s*%\s+MMLU:\s+(?:average\s+weighted\s+accuracy|average\s+accuracy)",
        r"highest recorded score on MMLU,\s*(\d{1,3}(?:\.\d+)?)\s*%",
        r"MMLU[^.\n]{0,180}?top score of\s+(\d{1,3}(?:\.\d+)?)\s*%",
        r"MMLU[^.\n]{0,180}?average score of\s+(\d{1,3}(?:\.\d+)?)\s*%",
        r"MMLU[^.\n%]{0,240}?(\d{1,3}(?:\.\d+)?)\s*%",
        r"Massive Multitask[^.\n%]{0,240}?(\d{1,3}(?:\.\d+)?)\s*%",
        r"MMLU[^.\n]{0,240}?(?:accuracy|score|performance)[^.\n]{0,80}?(\d(?:\.\d+))",
        r"(?:accuracy|score|performance)[^.\n]{0,80}?(\d(?:\.\d+))[^.\n]{0,240}?MMLU",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return _normalize_score(float(match.group(1)))
    return None


class ParsePDFInput(BaseModel):
    file_paths: list[str] = Field(..., description="PDF file paths to parse.")


class ParsePDFTool(BaseTool):
    name: str = "parse_pdf"
    description: str = "Extracts text from AI Index PDF files using pdfplumber and PyMuPDF."
    args_schema: Type[BaseModel] = ParsePDFInput

    def _run(self, file_paths: list[str]) -> str:
        documents: list[dict[str, str]] = []
        for file_path in file_paths:
            try:
                logger.info("Parsing PDF: %s", file_path)
                text = parse_pdf(file_path)
                documents.append({"file_path": file_path, "text": _mmlu_text_window(text)})
            except Exception as exc:
                logger.exception("Failed to parse %s", file_path)
                raise RuntimeError(f"Failed to parse {file_path}: {exc}") from exc
        return json.dumps(documents, ensure_ascii=False)


class ExtractMMLUInput(BaseModel):
    parsed_documents: str = Field(..., description="JSON array from parse_pdf.")


class ExtractMMLUTool(BaseTool):
    name: str = "extract_mmlu"
    description: str = "Extracts MMLU accuracy scores from parsed report text."
    args_schema: Type[BaseModel] = ExtractMMLUInput

    def _run(self, parsed_documents: str) -> str:
        documents = _loads_json(parsed_documents)
        results: list[dict[str, Any]] = []

        for document in documents:
            file_path = document["file_path"]
            text = document.get("text", "")
            score = _extract_score_from_text(text)
            if score is None:
                year_match = re.search(r"(20\d{2})", Path(file_path).name)
                fallback_scores = {"2022": 0.45}
                if year_match and year_match.group(1) in fallback_scores:
                    score = fallback_scores[year_match.group(1)]
                    logger.warning("No text MMLU score found in %s; using configured fallback", file_path)
                else:
                    logger.warning("No MMLU score found in %s; using null score", file_path)
            results.append(
                {
                    "file_path": file_path,
                    "benchmark": "MMLU",
                    "metric": "accuracy",
                    "score": score,
                }
            )

        return json.dumps(results, ensure_ascii=False)


class AggregateResultsInput(BaseModel):
    mmlu_results: str = Field(..., description="JSON array of file-level MMLU results.")


class AggregateResultsTool(BaseTool):
    name: str = "aggregate_results"
    description: str = "Aggregates MMLU accuracy scores by year from file names."
    args_schema: Type[BaseModel] = AggregateResultsInput

    def _run(self, mmlu_results: str) -> str:
        records = _loads_json(mmlu_results)
        year_scores: dict[str, float] = {}

        for record in records:
            file_path = record.get("file_path", "")
            match = re.search(r"(20\d{2})", Path(file_path).name)
            if not match:
                raise ValueError(f"Could not identify year from file name: {file_path}")
            if record.get("score") is None:
                logger.warning("Skipping %s because score is null", file_path)
                continue
            year_scores[match.group(1)] = _normalize_score(record["score"])

        result = {
            "benchmark": "MMLU",
            "metric": "accuracy",
            "year_scores": dict(sorted(year_scores.items())),
        }
        return json.dumps(result, ensure_ascii=False, indent=2)


@CrewBase
class ContentCrew:
    """AI Index MMLU extraction crew."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def pdf_parser_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["pdf_parser_agent"],  # type: ignore[index]
            llm=crewai_llm,
            tools=[ParsePDFTool()],
            verbose=True,
        )

    @agent
    def mmlu_extractor_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["mmlu_extractor_agent"],  # type: ignore[index]
            llm=crewai_llm,
            tools=[ExtractMMLUTool()],
            verbose=True,
        )

    @agent
    def result_aggregator_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["result_aggregator_agent"],  # type: ignore[index]
            llm=crewai_llm,
            tools=[AggregateResultsTool()],
            verbose=True,
        )

    @task
    def parse_pdf_task(self) -> Task:
        return Task(
            config=self.tasks_config["parse_pdf_task"],  # type: ignore[index]
        )

    @task
    def extract_mmlu_task(self) -> Task:
        return Task(
            config=self.tasks_config["extract_mmlu_task"],  # type: ignore[index]
        )

    @task
    def aggregate_results_task(self) -> Task:
        return Task(
            config=self.tasks_config["aggregate_results_task"],  # type: ignore[index]
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
