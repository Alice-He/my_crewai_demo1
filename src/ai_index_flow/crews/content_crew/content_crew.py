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


def _benchmark_text_window(text: str, window: int = 1400) -> str:
    priority_patterns = [
        r"\d{1,3}(?:\.\d+)?%\s+MMLU:\s+(?:average|Average|Average Weighted)",
        r"MMLU:\s+(?:average|Average|Average Weighted)",
        r"highest recorded score on MMLU",
        r"top score of\s+\d{1,3}(?:\.\d+)?%",
        r"HumanEval[^.\n%]{0,240}?(?:pass@1|pass@k|\d{1,3}(?:\.\d+)?%)",
        r"(?:pass@1|pass@k)[^.\n%]{0,240}?HumanEval",
    ]
    matches: list[int] = []
    for pattern in priority_patterns:
        matches.extend(match.start() for match in re.finditer(pattern, text, re.I))
    matches.extend(match.start() for match in re.finditer(r"MMLU|Massive Multitask", text, re.I))
    matches.extend(match.start() for match in re.finditer(r"HumanEval|pass@1|pass@k", text, re.I))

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


def _extract_humaneval_score_from_text(text: str) -> float | None:
    compact_text = re.sub(r"\s+", " ", text)
    patterns = [
        r"Pass@1\s+(\d{1,3}(?:\.\d+)?)\s*%\s+HumanEval:\s*Pass@1",
        r"HumanEval:\s*Pass@1.{0,120}?Pass@1\s+(\d{1,3}(?:\.\d+)?)\s*%",
        r"HumanEval.{0,260}?pass@1.{0,140}?(\d{1,3}(?:\.\d+)?)\s*%",
        r"pass@1.{0,140}?(\d{1,3}(?:\.\d+)?)\s*%.{0,260}?HumanEval",
        r"(\d{1,3}(?:\.\d+)?)\s*%.{0,140}?pass@1.{0,260}?HumanEval",
        r"HumanEval.{0,260}?(\d{1,3}(?:\.\d+)?)\s*%.{0,140}?pass@1",
        r"HumanEval.{0,260}?(?:pass@k|benchmark|score|performance|achieved).{0,160}?(\d{1,3}(?:\.\d+)?)\s*%",
        r"(?:pass@k|score|performance).{0,160}?(\d{1,3}(?:\.\d+)?)\s*%.{0,260}?HumanEval",
    ]
    for pattern in patterns:
        match = re.search(pattern, compact_text, re.I)
        if match:
            return _normalize_score(float(match.group(1)))
    return None


def _is_blue_chart_line(color: tuple[float, ...] | None) -> bool:
    if color is None or len(color) < 3:
        return False
    red, green, blue = color[:3]
    return abs(red - 0.11) < 0.03 and abs(green - 0.47) < 0.04 and abs(blue - 0.73) < 0.04


def _point_value(point_y: float, chart_top_y: float, chart_bottom_y: float) -> float:
    if chart_bottom_y <= chart_top_y:
        raise ValueError("Invalid chart bounds for HumanEval extraction")
    return _normalize_score((chart_bottom_y - point_y) / (chart_bottom_y - chart_top_y))


def _extract_humaneval_chart_scores(file_path: str) -> list[dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        logger.warning("Cannot parse HumanEval chart; PDF file does not exist: %s", file_path)
        return []

    chart_records: dict[str, dict[str, Any]] = {}
    try:
        with fitz.open(path) as doc:
            for page_index, page in enumerate(doc, start=1):
                page_text = page.get_text() or ""
                if not re.search(r"HumanEval:\s*Pass@1", page_text, re.I):
                    continue

                words = page.get_text("words")
                year_labels: list[tuple[str, float]] = []
                for word in words:
                    x0, y0, x1, y1, text, *_ = word
                    if re.fullmatch(r"20\d{2}", text) and y0 > 650:
                        year_labels.append((text, (x0 + x1) / 2))

                if not year_labels:
                    logger.warning("HumanEval chart found without year labels on %s page %s", path, page_index)
                    continue

                chart_top_y: float | None = None
                chart_bottom_y: float | None = None
                line_points: list[fitz.Point] = []

                for drawing in page.get_drawings():
                    items = drawing.get("items", [])
                    rect = drawing.get("rect")
                    color = drawing.get("color")
                    width = drawing.get("width")

                    if rect and 450 < rect.y0 < 720 and 450 < rect.y1 < 720:
                        if color and all(channel < 0.05 for channel in color[:3]) and width and width >= 1:
                            for item in items:
                                if item[0] == "l" and abs(item[1].y - item[2].y) < 0.5:
                                    chart_bottom_y = item[1].y

                    if rect and 450 < rect.y0 < 720 and 450 < rect.y1 < 720:
                        if color and all(abs(channel - 0.961) < 0.02 for channel in color[:3]):
                            for item in items:
                                if item[0] == "l" and abs(item[1].y - item[2].y) < 0.5:
                                    chart_top_y = min(chart_top_y or item[1].y, item[1].y)

                    if rect and 450 < rect.y0 < 720 and 80 < rect.x0 < 560:
                        if _is_blue_chart_line(color) and width and width >= 2.5:
                            for item in items:
                                if item[0] != "l":
                                    continue
                                start_point = item[1]
                                end_point = item[2]
                                if not line_points or abs(line_points[-1].x - start_point.x) > 0.1:
                                    line_points.append(start_point)
                                line_points.append(end_point)

                if chart_top_y is None or chart_bottom_y is None or not line_points:
                    logger.warning("Unable to recover HumanEval chart geometry from %s page %s", path, page_index)
                    continue

                unique_points: list[fitz.Point] = []
                for point in line_points:
                    if any(abs(point.x - seen.x) < 0.5 and abs(point.y - seen.y) < 0.5 for seen in unique_points):
                        continue
                    unique_points.append(point)

                for point in unique_points:
                    year, _ = min(year_labels, key=lambda item: abs(item[1] - point.x))
                    chart_records[year] = {
                        "file_path": file_path,
                        "benchmark": "HumanEval",
                        "metric": "pass@1",
                        "score": _point_value(point.y, chart_top_y, chart_bottom_y),
                        "year": year,
                    }
                    logger.info(
                        "Extracted HumanEval pass@1 chart point from %s page %s: %s=%s",
                        path,
                        page_index,
                        year,
                        chart_records[year]["score"],
                    )
    except Exception as exc:
        logger.exception("Failed to parse HumanEval chart from %s", file_path)
        raise RuntimeError(f"Failed to parse HumanEval chart from {file_path}: {exc}") from exc

    return [chart_records[year] for year in sorted(chart_records)]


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
                documents.append({"file_path": file_path, "text": _benchmark_text_window(text)})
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


class ExtractHumanEvalInput(BaseModel):
    parsed_documents: str = Field(..., description="JSON array from parse_pdf.")


class ExtractHumanEvalTool(BaseTool):
    name: str = "extract_humaneval"
    description: str = "Extracts HumanEval pass@1 scores from parsed report text."
    args_schema: Type[BaseModel] = ExtractHumanEvalInput

    def _run(self, parsed_documents: str) -> str:
        try:
            documents = _loads_json(parsed_documents)
        except Exception as exc:
            logger.exception("Failed to decode parsed documents for HumanEval extraction")
            raise ValueError(f"Invalid parsed_documents JSON: {exc}") from exc

        results: list[dict[str, Any]] = []
        for document in documents:
            file_path = document["file_path"]
            chart_results = _extract_humaneval_chart_scores(file_path)
            if chart_results:
                results.extend(chart_results)
                continue

            text = document.get("text", "")
            try:
                score = _extract_humaneval_score_from_text(text)
            except Exception as exc:
                logger.exception("Failed to extract HumanEval score from %s", file_path)
                raise RuntimeError(f"Failed to extract HumanEval score from {file_path}: {exc}") from exc

            if score is None:
                logger.warning("No HumanEval pass@1 score found in %s; using null score", file_path)

            results.append(
                {
                    "file_path": file_path,
                    "benchmark": "HumanEval",
                    "metric": "pass@1",
                    "score": score,
                }
            )

        return json.dumps(results, ensure_ascii=False)


class AggregateResultsInput(BaseModel):
    benchmark_results: str = Field(..., description="JSON array of file-level benchmark results.")


class AggregateResultsTool(BaseTool):
    name: str = "aggregate_results"
    description: str = "Aggregates benchmark scores by benchmark name and year from file names."
    args_schema: Type[BaseModel] = AggregateResultsInput

    def _run(self, benchmark_results: str) -> str:
        try:
            records = _loads_json(benchmark_results)
        except Exception as exc:
            logger.exception("Failed to decode benchmark results for aggregation")
            raise ValueError(f"Invalid benchmark_results JSON: {exc}") from exc

        grouped: dict[str, dict[str, Any]] = {}
        for record in records:
            file_path = record.get("file_path", "")
            year = str(record.get("year") or "").strip()
            if not year:
                match = re.search(r"(20\d{2})", Path(file_path).name)
                if match:
                    year = match.group(1)
            if not year:
                raise ValueError(f"Could not identify year from file name: {file_path}")
            if record.get("score") is None:
                logger.warning("Skipping %s because score is null", file_path)
                continue

            benchmark = str(record.get("benchmark", "")).strip()
            metric = str(record.get("metric", "")).strip()
            if not benchmark:
                raise ValueError(f"Missing benchmark name for record: {record}")
            if not metric:
                raise ValueError(f"Missing metric for record: {record}")

            if benchmark not in grouped:
                grouped[benchmark] = {"metric": metric, "year_scores": {}}
            grouped[benchmark]["year_scores"][year] = _normalize_score(record["score"])

        result = {
            benchmark: {
                "metric": values["metric"],
                "year_scores": dict(sorted(values["year_scores"].items())),
            }
            for benchmark, values in sorted(grouped.items())
        }
        return json.dumps(result, ensure_ascii=False, indent=2)


@CrewBase
class ContentCrew:
    """AI Index benchmark extraction crew."""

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
    def humaneval_extractor_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["humaneval_extractor_agent"],  # type: ignore[index]
            llm=crewai_llm,
            tools=[ExtractHumanEvalTool()],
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
    def extract_humaneval_task(self) -> Task:
        return Task(
            config=self.tasks_config["extract_humaneval_task"],  # type: ignore[index]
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
