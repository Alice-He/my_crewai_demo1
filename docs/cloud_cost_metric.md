# Cloud Cost Metric

## 1. 指标定义与单位

理论单位算力租赁成本用于衡量云厂商公开实例小时报价在统一理论算力口径下的标准化成本。

- 指标英文标识：`theoretical_unit_compute_rental_cost`
- 中文名称：理论单位算力租赁成本
- 单位：`USD_per_1e18_FLOPs`

## 2. 公式变量

```text
total_flops_per_hour =
    gpu_count × peak_flops_per_second × 3600

price_per_hour_usd =
    price_per_hour / fx.rate

cost_per_1e18_flops =
    (price_per_hour_usd / total_flops_per_hour) × 1e18
```

- `gpu_count`：实例包含的 GPU 数量，用于支持未来多 GPU 云实例。
- `peak_flops_per_second`：配置文件中的 GPU 峰值理论算力。
- `3600`：小时报价必须对应每小时可提供的理论 FLOPs。
- `price_per_hour`：CSV 中记录的源币种小时价格。
- `fx`：结构化汇率定义。当前 `quote_convention: CNY_per_USD` 和 `rate: 7.2` 表示 `1 USD = 7.2 CNY`，所以 CNY 小时报价需要除以 7.2 得到 USD。
- `1e18`：将单 FLOP 成本标准化到每 `1e18 FLOPs`。

## 2.1 CSV 字段与优先级

推荐生产 CSV schema：

```text
date,observed_at,retrieved_at,provider,region,instance_type,gpu,gpu_count,pricing_model,price_per_hour,currency,source_url,source_record_id
```

- `observed_at`：报价所属或观测日期；缺失时兼容旧字段 `date`。
- `retrieved_at`：外部价格源实际抓取时间；只有 CSV 或未来自动采集器提供时填写，缺失时为 `null`。
- `processed_at`：本系统处理并生成结果的时间；缺失时由运行时生成，并标记为 `runtime_generated`。
- `source_record_id`：官方 SKU、报价记录 ID 或外部数据记录 ID；缺失时保持 `null`，不得虚构。

当 CSV 提供 `provider`、`region`、`instance_type`、`gpu_count`、`pricing_model`、`source_url` 等字段时，优先使用 CSV 值；只有旧 CSV 缺失时才使用 YAML 默认值。正式输出中的 `field_sources` 会标记字段来自 `csv`、`yaml_default`、`runtime_generated`、`null` 或配置文件。

## 3. 为什么不是实际训练成本

该指标基于峰值理论算力和公开租赁价格，不代表实际训练吞吐。实际训练成本还会受到 GPU 利用率、通信开销、框架效率、存储、网络、CPU、调度等待、故障重试等因素影响。

当前 A10 profile 使用 `compute_precision: FP16_tensor_core_peak_dense`，`theoretical_or_measured: theoretical_peak`。`125e12 FLOPs/s` 表示未启用结构化稀疏性的 FP16 Tensor Core 理论峰值，不应与稀疏性峰值或实际训练吞吐混合。

A10 当前 `compute_profile_id` 为 `a10_fp16_tensor_core_peak_dense_125e12`，该 ID 会进入 `series_scope`，用于防止未来不同算力口径被错误聚合。

## 4. 年度快照算术均值

当前数据是离散价格快照，不具备完整月份覆盖证明。因此年度结果使用 `annual_snapshot_arithmetic_mean`，只对同一年实际观测到的快照做算术平均，不插值、不补全、不伪造缺失月份。

## 5. coverage_status 判定

- `single_snapshot`：同一年只有一条观测记录。
- `partial_snapshot_coverage`：同一年有多条观测记录，但没有完整全年覆盖证明。
- `full_year_coverage`：仅当未来建立完整、可证明的全年覆盖规则后才允许使用。

## 6. 未来接入 AWS、Azure

新增云厂商时应扩展：

- `document/cost/config/providers.yaml`：新增 provider、region、pricing_model、结构化 `fx`、pricing_basis 等字段。
- `document/cost/config/gpu_compute_profiles.yaml`：新增 GPU 型号、算力口径 ID、峰值理论算力和计算精度说明。
- 成本 CSV：提供 `date`、`gpu_model` 或 `gpu`、价格字段；多 GPU 实例建议提供 `gpu_count`、`instance_type`、`region`、`pricing_model`。

`source_url` 在旧 CSV 兼容模式下可暂时由 YAML 默认值提供；客户部署时必须填写官方价格页或 API 地址。生产严格模式下，如果 CSV 和 YAML 都没有 `source_url`，系统应报错或至少输出明确 warning。不要使用虚假的占位 URL 伪装为真实来源。

固定汇率 `fixed_reference_rate` 适合标准化纵向比较，但不等同于各观测日实际外汇成本。客户如需财务口径，应为每条记录补充观测日对应的正式汇率来源，并在 `fx.reference` 中说明。

正式输出使用结构化 `fx` 字段保存汇率元数据：

```json
{
  "source_currency": "CNY",
  "target_currency": "USD",
  "quote_convention": "CNY_per_USD",
  "rate": 7.2,
  "method": "fixed_reference_rate",
  "reference": "Internal normalization reference rate; not historical spot FX."
}
```

如果旧 CSV 缺少 `instance_type`，兼容模式会输出 `instance_type: "unknown"`，同时在 `data_quality` 中标记 `prototype_incomplete_metadata`。该结果适合阿里云 A10 纵向跟踪，不适合作为严格跨云比较序列。

## 7. 跨云比较可比性

只有 `provider`、`region`、`instance_type`、`gpu_model`、`gpu_count`、`compute_profile_id`、`pricing_model`、`compute_precision` 等字段可追溯时，结果才具备可比性。不同 GPU、不同地区、不同计费模式或不同理论算力口径不得强行混合为单一云厂商指数。

## 8. 当前阿里云数据局限性

当前阿里云 CSV 只包含日期、GPU 型号和 CNY 小时报价；region、GPU 数量、计费模式、来源名称等由 provider 配置补齐。数据是价格快照，不证明完整全年覆盖，因此输出只表示当前输入数据覆盖范围内的理论单位算力租赁成本。
