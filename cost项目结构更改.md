**只读验收报告**

**1. 文件清单**

新增文件：

- `src/ai_index_flow/crews/cost_crew/__init__.py`  
  用途：声明 Cloud Cost Crew 独立模块。

- `src/ai_index_flow/crews/cost_crew/agents.yaml`  
  用途：定义 `cloud_cost_calculation_agent`，职责是调用确定性成本计算 Tool，不自行计算。

- `src/ai_index_flow/crews/cost_crew/tasks.yaml`  
  用途：定义 `compute_cloud_cost_task`，输入 CSV、provider 配置、GPU 算力配置。

- `src/ai_index_flow/crews/cost_crew/cost_crew.py`  
  用途：定义独立 `CloudCostCrew`，继续使用现有 DeepSeek `crewai_llm` 配置。

- `src/ai_index_flow/crews/cost_crew/tools/__init__.py`  
  用途：声明 cost tools 包。

- `src/ai_index_flow/crews/cost_crew/tools/cloud_cost_tool.py`  
  用途：通用云算力成本确定性计算 Tool，支持默认正式输出和 `include_audit=True` 审计模式。

- `document/cost/config/providers.yaml`  
  用途：配置阿里云 provider 元数据、地区、计费模式、源币种、汇率、默认 GPU 数量等。

- `document/cost/config/gpu_compute_profiles.yaml`  
  用途：配置 A10 理论峰值算力、计算口径 ID、计算精度说明。

- `docs/cloud_cost_metric.md`  
  用途：中文说明指标定义、公式、年度快照均值、覆盖状态、AWS/Azure 扩展方式与局限性。

- `tests/test_cloud_cost_tool.py`  
  用途：新增 Cloud Cost Tool 的 5 个 pytest 单元测试。

- `output/alibaba_cost_trend.json`  
  用途：当前阿里云成本正式输出结果。

修改文件：

- `src/ai_index_flow/main.py`  
  修改内容：新增 `run_cost()` 独立入口；`kickoff()` 已恢复为只运行 benchmark flow。  
  原因：让 cost crew 可单独运行，不改变 benchmark 默认命令行为。

- `pyproject.toml`  
  修改内容：新增运行时依赖 `pandas>=2.3.3`；新增脚本 `run_cost = "ai_index_flow.main:run_cost"`；新增 dev 依赖组 `pytest>=9.1.1`。  
  原因：`pandas` 用于确定性读取/聚合 CSV；`run_cost` 用于独立运行 cost crew；`pytest` 用于测试。

删除文件：

- `src/ai_index_flow/crews/cost_crew/tools/cost_tools.py`  
  原用途：此前仅面向 Alibaba A10 的成本计算 Tool。  
  删除原因：被通用 `cloud_cost_tool.py` 替代，支持 provider/GPU 配置化和未来 AWS/Azure。  
  特别说明：不属于 benchmark、PDF、MMLU、HumanEval 或 result aggregator；属于此前新增的原 cost 实现。

- `src/ai_index_flow/crews/cost_crew/config/agents.yaml`  
  原用途：此前 Alibaba cost agent 配置。  
  删除原因：按目标结构迁移为 `src/ai_index_flow/crews/cost_crew/agents.yaml`。  
  特别说明：不属于 benchmark 模块；属于此前新增的原 cost 实现。

- `src/ai_index_flow/crews/cost_crew/config/tasks.yaml`  
  原用途：此前 Alibaba cost task 配置。  
  删除原因：按目标结构迁移为 `src/ai_index_flow/crews/cost_crew/tasks.yaml`。  
  特别说明：不属于 benchmark 模块；属于此前新增的原 cost 实现。

当前 Git 状态中还显示 `document/hai_ai_index_report_2025.pdf` 与 `output/benchmark_year_scores.json` 有改动；它们不是本次 Cloud Cost Crew 代码改造的目标文件，我本次只读验收未修改它们。

**2. Benchmark 流水线是否保持不变**

原 benchmark 运行命令：

```bash
uv run kickoff
```

当前 benchmark 运行命令：

```bash
uv run kickoff
```

是否完全一致：是，命令仍然一致。

当前 `kickoff()` 调用路径仍是：

```text
ai_index_flow.main:main
→ kickoff()
→ AIIndexFlow().kickoff()
→ parse_pdf
→ extract_mmlu
→ extract_humaneval
→ aggregate_results
```

当前 benchmark 是否仍然只运行 PDF 解析、MMLU、HumanEval 和原 result aggregator：从 `main.py` 只读检查结果看，是。`kickoff()` 内不再调用 cost tool，也不再写 `alibaba_cost_trend.json`。

benchmark 默认输出路径、JSON schema 和输出内容是否发生变化：代码层面未改 benchmark schema，默认仍写：

```text
output/benchmark_year_scores.json
```

但当前 Git 状态显示该输出文件已有工作区改动；本次只读验收未重新运行 benchmark，因此不判断其内容变化来源。

是否执行过 benchmark 回归测试：本次只读验收没有执行。原因是 benchmark 运行会写 `output/benchmark_year_scores.json`，用户要求“不要修改任何文件”。因此未运行：

```bash
uv run kickoff
```

**3. Cost 独立运行方式**

cost crew 实际运行命令：

```bash
uv run run_cost
```

完整调用路径：

```text
pyproject.toml [project.scripts]
→ run_cost = ai_index_flow.main:run_cost
→ src/ai_index_flow/main.py::run_cost()
→ CloudCostCrew().compute_cloud_cost_task()
→ CloudCostTool()._run(...)
→ compute_cloud_cost_trend(...)
→ output/alibaba_cost_trend.json
```

实际读取路径：

```text
CSV:
document/cost/alibaba_gpu_cost.csv

provider 配置:
document/cost/config/providers.yaml

GPU 算力配置:
document/cost/config/gpu_compute_profiles.yaml
```

默认是否关闭 audit/debug：是。`run_cost()` 中显式传入：

```python
include_audit=False
```

默认正式输出不包含 `debug` 或 `audit`。

启用 `include_audit=True` 的方式：

```python
from ai_index_flow.crews.cost_crew.tools.cloud_cost_tool import compute_cloud_cost_trend

result = compute_cloud_cost_trend(
    csv_path="document/cost/alibaba_gpu_cost.csv",
    provider_config_path="document/cost/config/providers.yaml",
    gpu_compute_config_path="document/cost/config/gpu_compute_profiles.yaml",
    provider_id="alibaba_cloud",
    include_audit=True,
)
```

**4. 当前阿里云结果可追溯性**

最终输出中包含：

- `provider`：有，`series_scope.provider`
- `region`：有，`series_scope.region`
- `instance_type`：有，`series_scope.instance_type`
- `gpu_model`：有，`series_scope.gpu_model`
- `gpu_count`：有，`series_scope.gpu_count`
- `compute_profile_id`：有，`series_scope.compute_profile_id`
- `compute_precision`：有，`series_scope.compute_precision`
- `pricing_model`：有，`series_scope.pricing_model`
- `source_name`：有，`source_summary.source_name`
- `source_url`：有，`source_summary.source_url`
- `currency`：有，`source_summary.currency`
- `exchange_rate_to_usd`：有，`source_summary.exchange_rate_to_usd`
- `observed_dates`：有，每个年份下都有
- `observation_count`：有，每个年份下都有
- `aggregation_method`：有，每个年份下都有
- `coverage_status`：有，每个年份下都有

当前 CSV 只有：

```text
date,gpu,price_per_hour_cny
```

无法从 CSV 获取、由 YAML 默认配置补齐的字段：

- `region`：来自 `providers.yaml` 的 `region: cn-shanghai`
- `instance_type`：来自 `providers.yaml` 的 `default_instance_type: unknown`
- `gpu_count`：来自 `providers.yaml` 的 `default_gpu_count: 1`
- `pricing_model`：来自 `providers.yaml` 的 `pricing_model: on_demand`
- `source_name`：来自 `providers.yaml`
- `source_url`：来自 `providers.yaml`
- `currency`：来自 `providers.yaml` 的 `source_currency: CNY`
- `exchange_rate_to_usd`：来自 `providers.yaml`
- `compute_profile_id`：来自 `gpu_compute_profiles.yaml`
- `compute_precision`：来自 `gpu_compute_profiles.yaml`

这些默认值都会清晰显示在最终 JSON 的 `series_scope` 或 `source_summary` 中。

**5. AWS/Azure 扩展验证**

不需要现在接入 AWS/Azure。

未来新增 AWS 或 Azure 时，需要新增：

- 对应 CSV，例如：
  - `document/cost/aws_gpu_cost.csv`
  - `document/cost/azure_gpu_cost.csv`

- 在 `document/cost/config/providers.yaml` 中新增 provider 配置：
  - `provider_id`
  - `region`
  - `pricing_model`
  - `default_gpu_count`
  - `source_currency`
  - `exchange_rate_to_usd`
  - `default_instance_type`
  - `source_name`
  - `source_url`
  - `pricing_basis`

- 在 `document/cost/config/gpu_compute_profiles.yaml` 中新增 GPU profile：
  - `gpu_model`
  - `compute_profile_id`
  - `peak_flops_per_second`
  - `compute_precision`
  - `source_note`

是否需要修改 `cloud_cost_tool.py` 的核心计算公式：不需要。当前公式已经是通用形式：

```text
(price_per_hour_usd / (gpu_count * peak_flops_per_second * 3600)) * 1e18
```

是否需要复制 `cost_crew.py`、`agents.yaml` 或 `tasks.yaml`：不需要。现有 Cloud Cost Crew 是通用 crew，通过不同 CSV、provider 配置和 GPU profile 接入不同云厂商。

如何避免错误聚合：`cloud_cost_tool.py` 使用以下字段组成 `series_scope` key，只有这些字段完全一致才会进入同一年度序列：

```text
provider
region
instance_type
gpu_model
gpu_count
compute_profile_id
compute_precision
pricing_model
```

因此不同 GPU、不同 GPU 数量、不同地区、不同计费模式、不同计算口径不会被混到同一年度序列中。

**6. 测试与运行环境**

pytest 实际执行命令：

```bash
uv run pytest tests/test_cloud_cost_tool.py -q
```

测试结果：

```text
5 passed in 2.80s
```

5 个测试分别验证：

- `test_single_a10_record_cost_matches_formula`  
  验证 A10、单 GPU、20 CNY/小时、汇率 7.2 时，单条成本符合公式。

- `test_annual_grouping_keeps_distinct_series_scope_separate`  
  验证不同 `series_scope`，例如不同 region，不会聚合到同一年度序列。

- `test_single_year_observation_is_single_snapshot`  
  验证单条年份数据标记为 `single_snapshot`。

- `test_default_output_has_no_debug_or_audit`  
  验证 `include_audit=False` 时正式输出没有 `debug` 或 `audit`。

- `test_missing_gpu_profile_unknown_currency_and_missing_fields_error`  
  验证未配置 GPU profile、币种/价格字段不匹配、缺失必要字段时明确报错。

`pyproject.toml` 是否因安装 pytest 被更新：是，新增了：

```toml
[dependency-groups]
dev = [
    "pytest>=9.1.1",
]
```

锁文件是否被更新：只读检查中，`git diff -- uv.lock` 无输出，且 `git ls-files uv.lock` 无输出；也就是说当前 Git 视角下没有可见的已跟踪 `uv.lock` diff。

pytest 是否只作为开发依赖：是，`pytest` 在 `[dependency-groups].dev` 中，不在 `[project].dependencies` 运行时依赖中。

**7. 实际输出示例**

默认正式输出，不含 `debug` 或 `audit`：

```json
{
  "schema_version": "1.0",
  "module": "cloud_cost_crew",
  "metric": {
    "id": "theoretical_unit_compute_rental_cost",
    "name_zh": "理论单位算力租赁成本",
    "definition": "基于云厂商公开实例小时报价、GPU数量及配置化峰值理论算力计算的标准化单位算力租赁成本。",
    "unit": "USD_per_1e18_FLOPs",
    "formula": "(price_per_hour_usd / (gpu_count * peak_flops_per_second * 3600)) * 1e18"
  },
  "series": [
    {
      "series_scope": {
        "provider": "alibaba_cloud",
        "region": "cn-shanghai",
        "instance_type": "unknown",
        "gpu_model": "A10",
        "gpu_count": 1,
        "compute_profile_id": "a10_configured_peak_theoretical_125e12",
        "compute_precision": "configured_peak_theoretical",
        "pricing_model": "on_demand"
      },
      "source_summary": {
        "input_file": "document/cost/alibaba_gpu_cost.csv",
        "source_name": "Alibaba Cloud public pricing snapshot",
        "source_url": null,
        "currency": "CNY",
        "exchange_rate_to_usd": 7.2,
        "pricing_basis": "instance_hour"
      },
      "time_series": {
        "2023": {
          "value": 5.9413580246913575,
          "unit": "USD_per_1e18_FLOPs",
          "observation_count": 2,
          "observed_dates": ["2023-01", "2023-06"],
          "aggregation_method": "annual_snapshot_arithmetic_mean",
          "coverage_status": "partial_snapshot_coverage"
        }
      }
    }
  ]
}
```

`include_audit=True` 输出结构示例，省略部分重复数据：

```json
{
  "schema_version": "1.0",
  "module": "cloud_cost_crew",
  "metric": {
    "id": "theoretical_unit_compute_rental_cost",
    "unit": "USD_per_1e18_FLOPs"
  },
  "series": [
    {
      "series_scope": {
        "provider": "alibaba_cloud",
        "region": "cn-shanghai",
        "gpu_model": "A10",
        "gpu_count": 1
      },
      "time_series": {
        "2023": {
          "value": 5.9413580246913575,
          "observation_count": 2,
          "coverage_status": "partial_snapshot_coverage"
        }
      }
    }
  ],
  "audit": [
    {
      "row_index": 1,
      "observed_date": "2023-01",
      "raw_price_per_hour": 20.0,
      "source_currency": "CNY",
      "exchange_rate_to_usd": 7.2,
      "price_per_hour_usd": 2.7777777777777777,
      "gpu_count": 1,
      "peak_flops_per_second": 125000000000000.0,
      "total_flops_per_hour": 450000000000000000.0,
      "cost_per_1e18_flops": 6.172839506172839,
      "validation": {
        "gpu_profile_configured": true,
        "currency_matches_provider": true,
        "flops_per_hour_in_expected_range": true
      }
    }
  ]
}
```