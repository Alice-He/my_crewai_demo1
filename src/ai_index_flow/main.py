#!/usr/bin/env python
import json
import logging
import sys
from pathlib import Path

from crewai.flow.flow import Flow, and_, listen, start
from pydantic import BaseModel, Field

from ai_index_flow.crews.content_crew.content_crew import (
    AggregateResultsTool,
    ContentCrew,
    ExtractHumanEvalTool,
    ExtractMMLUTool,
    ParsePDFTool,
)
from ai_index_flow.crews.cost_crew.cost_crew import CloudCostCrew
from ai_index_flow.crews.cost_crew.tools.cloud_cost_tool import CloudCostTool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


class AIIndexState(BaseModel):
    pdf_files: list[str] = Field(default_factory=list)
    parsed_documents: str = "[]"
    mmlu_results: str = "[]"
    humaneval_results: str = "[]"
    final_result: str = "{}"


class AIIndexFlow(Flow[AIIndexState]):
    @start()
    def parse_pdf(self):
        logger.info("Scanning document/*.pdf")
        pdf_files = sorted(str(path) for path in Path("document").glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError("No PDF files found in document/*.pdf")

        self.state.pdf_files = pdf_files
        logger.info("Found %s PDF files", len(pdf_files))

        crew_base = ContentCrew()
        crew_base.parse_pdf_task()
        self.state.parsed_documents = ParsePDFTool()._run(pdf_files)
        return self.state.parsed_documents

    @listen(parse_pdf)
    def extract_mmlu(self, parsed_documents: str):
        logger.info("Extracting MMLU accuracy values")
        try:
            crew_base = ContentCrew()
            crew_base.extract_mmlu_task()
            self.state.mmlu_results = ExtractMMLUTool()._run(parsed_documents)
        except Exception:
            logger.exception("MMLU extraction failed")
            raise
        return self.state.mmlu_results

    @listen(parse_pdf)
    def extract_humaneval(self, parsed_documents: str):
        logger.info("Extracting HumanEval pass@1 values")
        try:
            crew_base = ContentCrew()
            crew_base.extract_humaneval_task()
            self.state.humaneval_results = ExtractHumanEvalTool()._run(parsed_documents)
        except Exception:
            logger.exception("HumanEval extraction failed")
            raise
        return self.state.humaneval_results

    @listen(and_(extract_mmlu, extract_humaneval))
    def aggregate_results(self):
        logger.info("Aggregating benchmark results by year")
        try:
            crew_base = ContentCrew()
            crew_base.aggregate_results_task()

            benchmark_results = json.dumps(
                json.loads(self.state.mmlu_results) + json.loads(self.state.humaneval_results),
                ensure_ascii=False,
            )
            self.state.final_result = AggregateResultsTool()._run(benchmark_results)
            output_dir = Path("output")
            output_dir.mkdir(exist_ok=True)
            (output_dir / "benchmark_year_scores.json").write_text(
                self.state.final_result,
                encoding="utf-8",
            )
        except Exception:
            logger.exception("Benchmark aggregation failed")
            raise
        return self.state.final_result


def kickoff():
    flow = AIIndexFlow()
    return flow.kickoff()


def main():
    result = kickoff()
    print(result)
    return 0


def plot():
    flow = AIIndexFlow()
    flow.plot()


def run_cost():
    CloudCostCrew().compute_cloud_cost_task()
    cost_result = CloudCostTool()._run(
        csv_path="document/cost/alibaba_gpu_cost.csv",
        provider_config_path="document/cost/config/providers.yaml",
        gpu_compute_config_path="document/cost/config/gpu_compute_profiles.yaml",
        provider_id="alibaba_cloud",
        include_audit=False,
    )
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    (output_dir / "alibaba_cost_trend.json").write_text(
        cost_result,
        encoding="utf-8",
    )
    print(cost_result)
    return 0


def run_with_trigger():
    return main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logger.exception("AI Index flow failed")
        sys.exit(f"AI Index flow failed: {exc}")
