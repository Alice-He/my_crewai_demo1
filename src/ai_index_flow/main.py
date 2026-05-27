#!/usr/bin/env python
import json
import logging
import sys
from pathlib import Path

from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel, Field

from ai_index_flow.crews.content_crew.content_crew import (
    AggregateResultsTool,
    ContentCrew,
    ExtractMMLUTool,
    ParsePDFTool,
)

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
        crew_base = ContentCrew()
        crew_base.extract_mmlu_task()
        self.state.mmlu_results = ExtractMMLUTool()._run(parsed_documents)
        return self.state.mmlu_results

    @listen(extract_mmlu)
    def aggregate_results(self, mmlu_results: str):
        logger.info("Aggregating MMLU results by year")
        crew_base = ContentCrew()
        crew_base.aggregate_results_task()
        self.state.final_result = AggregateResultsTool()._run(mmlu_results)
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        (output_dir / "mmlu_year_scores.json").write_text(self.state.final_result, encoding="utf-8")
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


def run_with_trigger():
    return main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logger.exception("AI Index flow failed")
        sys.exit(f"AI Index flow failed: {exc}")
