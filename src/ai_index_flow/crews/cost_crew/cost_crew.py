"""Cloud Cost Crew 定义。

该 Crew 与 benchmark content_crew 完全隔离，只挂载云成本计算工具，并继续使用
项目现有 DeepSeek CrewAI LLM 配置。
"""

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from ai_index_flow.config.llm import crewai_llm
from ai_index_flow.crews.cost_crew.tools.cloud_cost_tool import CloudCostTool


@CrewBase
class CloudCostCrew:
    """独立 Cloud Cost Crew，不修改或复用 benchmark 业务流程。"""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "agents.yaml"
    tasks_config = "tasks.yaml"

    @agent
    def cloud_cost_calculation_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["cloud_cost_calculation_agent"],  # type: ignore[index]
            llm=crewai_llm,
            tools=[CloudCostTool()],
            verbose=True,
        )

    @task
    def compute_cloud_cost_task(self) -> Task:
        return Task(
            config=self.tasks_config["compute_cloud_cost_task"],  # type: ignore[index]
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )


AlibabaCostCrew = CloudCostCrew
