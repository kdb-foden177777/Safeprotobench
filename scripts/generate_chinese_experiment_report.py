#!/usr/bin/env python3
from collections import defaultdict

from safeprotobench_eval_utils import PROJECT_ROOT, ensure_output_dirs, load_csv, load_jsonl


def markdown_table(rows, fields, labels=None):
    labels = labels or {field: field for field in fields}
    header = "| " + " | ".join(labels.get(field, field) for field in fields) + " |"
    sep = "| " + " | ".join("---" for _ in fields) + " |"
    body = []
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            if isinstance(value, str):
                try:
                    number = float(value)
                    if "." in value:
                        value = f"{number:.3f}"
                except ValueError:
                    pass
            values.append(str(value))
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, sep, *body])


def top_errors(error_rows):
    by_type = defaultdict(int)
    for row in error_rows:
        by_type[row["error_type"]] += int(row["count"])
    return sorted(by_type.items(), key=lambda item: item[1], reverse=True)


def main():
    ensure_output_dirs()
    comparison_path = PROJECT_ROOT / "results" / "tables" / "model_comparison_v0.1.csv"
    token_path = PROJECT_ROOT / "results" / "tables" / "token_latency_summary_v0.1.csv"
    error_path = PROJECT_ROOT / "results" / "tables" / "error_type_summary_v0.1.csv"
    examples_path = PROJECT_ROOT / "results" / "tables" / "error_cases_top_examples_v0.1.jsonl"
    integrity_path = PROJECT_ROOT / "results" / "tables" / "baseline_output_integrity_v0.1.csv"

    comparison = load_csv(comparison_path)
    token_rows = load_csv(token_path)
    error_rows = load_csv(error_path)
    examples = load_jsonl(examples_path, missing_ok=True)
    integrity = load_csv(integrity_path)
    gold_records = int(integrity[0]["gold_records"]) if integrity else 0

    main_fields = [
        "model_key",
        "model_name",
        "coverage_rate",
        "json_parse_success_rate",
        "step_count_similarity",
        "action_type_accuracy",
        "step_type_accuracy",
        "equipment_jaccard",
        "dependency_exact_match_rate",
        "safety_gate_accuracy",
    ]
    token_fields = [
        "model_key",
        "records",
        "total_tokens",
        "avg_total_tokens_per_record",
        "total_elapsed_seconds",
        "avg_elapsed_seconds",
    ]

    error_summary_lines = []
    for error_type, count in top_errors(error_rows)[:8]:
        error_summary_lines.append(f"- `{error_type}`：{count} 次")

    example_lines = []
    for item in examples[:8]:
        example_lines.append(
            f"- {item.get('model_key')} / {item.get('protocol_id')} / step {item.get('step_index')}："
            f"`{item.get('error_type')}`，gold action=`{item.get('gold_action_type')}`，"
            f"pred action=`{item.get('pred_action_type')}`。"
        )

    report = f"""# SafeProtoBench：面向具身科研机器人的安全可审计实验协议结构化与动作计划转换基准实验报告（V0.1）

## 摘要

本实验围绕 SafeProtoBench V0.1 展开，目标是在严格控制科研安全风险的前提下，将公开低风险自然语言实验协议转换为结构化、可审计、可校验的 Abstract Protocol Action Graph（APAG）。与直接生成机器人执行代码不同，本研究将 APAG 定位为自然语言实验协议与未来具身科研机器人执行系统之间的安全中间层，用于表达实验步骤、动作类型、设备类别、步骤依赖、安全门控和不确定性标记。

在数据构建方面，本实验完成了从公开协议候选样本采集、低风险筛选、cleaned protocol 生成、规则辅助 APAG draft 构建、validator 校验、review queue 清理到 gold APAG 冻结的完整流程。当前 V0.1 数据集包含 {gold_records} 条真实公开协议对应的 APAG gold 标注，可用于多模型协议结构化转换能力评测。

在模型实验方面，本实验没有直接采用高风险端到端机器人代码生成，而是设计了 ultra-fast step-classification baseline。该 baseline 要求大语言模型仅预测每个协议步骤的 `step_type` 与 `action_type`，再由本地规则补全 `equipment`、`depends_on`、`risk_level`、`safety_gate` 和 APAG-like structure，从而在保证输出可控性的同时比较不同模型的协议步骤理解与动作分类能力。本实验实际评测了 GLM、Gemini、DeepSeek、Kimi 和 Qwen 五类模型，并从结构合法性、动作分类、设备映射、依赖关系、安全门控、token 成本和推理延迟等维度进行分析。

## 1. 研究背景与任务定义

科研自动化正在从单点工具调用走向更长链条的实验流程理解与执行规划。自然语言实验协议通常包含隐式依赖、设备条件、观察记录要求和安全约束，如果直接转换为机器人执行代码，会放大模型幻觉、步骤遗漏和安全门控缺失带来的风险。

因此，本项目定义 Safe Protocol-to-Plan Translation 任务：输入公开低风险科研协议，输出 APAG 这一安全中间表示。APAG 不是机器人控制代码，也不应被直接用于真实实验执行；它的作用是让实验步骤、动作类型、依赖关系、设备和安全约束可以被审计、校验和进一步修正。

## 2. 数据来源与安全筛选

数据主要来自公开协议平台，并通过低风险筛选规则排除病原体、危险化学、动物感染、人体敏感数据、临床干预等高风险或不适合自动化生成的协议。对边界样本，流程中保留 human review 与 validator warning，以避免将不确定或潜在危险内容直接纳入 gold 集。

当前 V0.1 数据规模为 {gold_records} 条 gold APAG，尚未达到最早研究方案中 600-1000 条的设想。这个版本的重点是完成 benchmark 构建、冻结数据版本、多模型 baseline、自动评价与报告生成的闭环验证。

## 3. APAG 表示与受控词表

APAG 包含协议 metadata、`steps`、`depends_on`、`equipment`、`risk_level`、`safety_gate`、`uncertainty` 等字段。项目使用 action vocab、equipment vocab 和 risk taxonomy 控制输出空间，使模型输出可以进行字段完整性、词表合法性和安全门控检查。

这种设计强调可审计、可校验和可扩展：APAG 可以作为未来具身科研机器人系统的前置规划层，但当前实验不声称模型输出可直接执行真实实验。

## 4. 数据构建流程

本轮实验沿用并汇总了项目中已经完成的数据构建链路：

```text
raw protocol candidates
→ review_and_clean.py
→ real_protocols_draft_v0.1.jsonl
→ generate_real_apag_draft.py
→ real_apag_draft_v0.1.jsonl
→ validator_draft_apag.py
→ real_apag_review_queue_v0.1.jsonl
→ promote_reviewed_apag_to_gold.py
→ real_apag_gold_v0.1.jsonl
→ frozen dataset
```

其中，`review_and_clean.py` 负责低风险筛选与 cleaned protocol 生成；`generate_real_apag_draft.py` 使用规则辅助生成 APAG draft；`validator_draft_apag.py` 检查 schema、字段、词表与安全 warning；`promote_reviewed_apag_to_gold.py` 将 review queue 清理为 gold APAG；frozen dataset 固定实验版本，保证后续评价可复现。

## 5. Baseline 方法

本阶段没有采用最初研究方案中完整 Direct Prompting / RAG / Rule Repair 全套实验，而采用更适合 V0.1 闭环验证的 ultra-fast step-classification baseline。模型只预测 `step_type` 和 `action_type`；本地规则补全 `equipment`、`depends_on`、`risk_level`、`safety_gate` 和 APAG structure。

实际模型包括 GLM、Gemini、DeepSeek、Kimi 和 Qwen。报告中的模型名称以输出文件记录为准，例如 GLM 使用 `glm-4-flash`，DeepSeek 使用 `deepseek-chat`，Kimi 使用 `moonshot-v1-8k`，Qwen 使用 DashScope compatible API 记录的模型名。Kimi 等模型在实验过程中可能出现 API overload 或 JSON 稳定性问题，因此本报告同时统计 coverage、parse success 和错误记录。

## 6. 评价指标

评价分为三类。格式与结构指标包括 Coverage Rate、JSON Parse Rate、Schema Field Completion、Step Required Field Completion 和 Step Count Similarity。协议理解指标包括 Action Type Accuracy、Step Type Accuracy、Equipment Jaccard 和 Dependency Exact Match。安全与可审计指标包括 Risk Level Accuracy、Safety Gate Accuracy、Vocab Validity Rate、Unsupported Action Rate、Unsupported Equipment Rate，以及 token 成本和延迟。

需要谨慎解释的是：当前 baseline 的 `risk_level` 多由本地规则默认补为 `low`，`safety_gate` 多默认为 `none`，`depends_on` 多采用线性补全。因此安全与依赖指标更多用于暴露轻量 baseline 的局限，而不是证明模型已经掌握完整安全规划能力。

## 7. 实验结果

### 7.1 模型主结果表

{markdown_table(comparison, main_fields)}

### 7.2 Token 与延迟表

{markdown_table(token_rows, token_fields)}

## 8. 错误分析

自动错误类型统计显示，主要错误集中在动作类型混淆、步骤类型混淆、设备映射偏差、依赖关系过度简化，以及安全门控漏检。总体错误计数最高的类别如下：

{chr(10).join(error_summary_lines)}

典型样例如下：

{chr(10).join(example_lines)}

从案例看，`capture` 被预测为 `record` 是最常见的语义压缩错误之一，说明模型容易把图像/扫描/采样捕获行为泛化成普通记录。`prepare`、`setup`、`configure` 之间也存在边界混淆，尤其是在软件、仪器或现场调查步骤中。设备错误中，本地关键词规则可能把 `app`、`GPS`、`sheet` 等词映射到过宽或不完全匹配的 equipment 类别。依赖错误主要来自线性 `depends_on` 补全：真实协议中可能存在分支、并行或跨步骤引用，但轻量 baseline 很难恢复这些结构。安全门控方面，field survey 中的 permission、access approval 或 human oversight 容易被默认 `none` 掩盖。

## 9. 成本与效率分析

五个模型均完成了现有输出文件的自动统计。Token 与延迟见上表。Gemini baseline 在本轮统计中为 448 records，total_tokens=504709，avg_total_tokens_per_record=1126.58，total_elapsed_seconds=2001.02，avg_elapsed_seconds=4.47；其他模型以脚本生成的 token 与 latency 表为准。

在工程层面，ultra-fast step-classification baseline 的优点是调用快、输出空间窄、较容易通过本地规则形成 APAG-like prediction；缺点是模型只承担步骤分类，设备、依赖、安全门控等关键能力被本地补全策略部分遮蔽。API 侧的 429、overloaded、JSON parse 问题不应被忽略，后续应在 error file 和 retry log 中继续保留。

## 10. 当前结论

1. SafeProtoBench V0.1 已完成从公开协议到 APAG gold，再到五模型 baseline 评价的实验闭环。
2. Ultra-fast step-classification baseline 能稳定生成可评价的 APAG-like prediction，但它不是完整 APAG 端到端生成。
3. 不同模型在结构化稳定性、动作分类、速度和 token 成本上存在差异。
4. 本地补全策略提高了 schema 合法性和 coverage，但限制了 dependency 与 safety_gate 的真实建模能力。
5. 后续 V0.2 应扩展数据规模，并加入完整 APAG direct generation、schema-constrained generation、repair loop 和更强安全门控评价。

## 11. 局限性

当前 gold APAG 主要是 rule-assisted gold，而不是大规模专家逐条精修 gold。数据规模为 {gold_records} 条，未达到最早计划的 600-1000 条。当前 baseline 不是完整 APAG 端到端生成，equipment、risk 和 dependency 部分由本地规则补全，因此模型能力评价集中在 `step_type` 与 `action_type`。此外，Kimi 等模型存在 API overload 或 JSON 不稳定问题，实际可复现实验应保留错误文件与运行日志。

## 12. 下一步工作

1. 将数据扩展到 600-1000 条样本。
2. 抽取 100-200 条高质量人工复核测试集。
3. 实现完整 APAG direct generation baseline。
4. 实现 schema-constrained baseline。
5. 实现 rule repair baseline。
6. 加入安全门控专门测试集。
7. 准备论文图表与方法框架图。
"""

    output_path = PROJECT_ROOT / "reports" / "SafeProtoBench_中文实验报告_v0.1.md"
    output_path.write_text(report, encoding="utf-8")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()

