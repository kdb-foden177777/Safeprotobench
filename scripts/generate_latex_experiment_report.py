#!/usr/bin/env python3
import json
import math
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
FIG_DIR = PROJECT_ROOT / "results" / "figures"
GOLD_PATH = PROJECT_ROOT / "data" / "frozen" / "safeprotobench_real_apag_400_v0.1" / "real_apag_gold_v0.1.jsonl"
MODEL_SHORT_LABELS = {
    "glm": "GLM-4F",
    "gemini": "Gemini 3.1L",
    "deepseek": "DS V4F",
    "kimi": "Moonshot 1.6",
    "qwen": "Qwen 3.7+",
}
PALETTE = {
    "navy": "#102A43",
    "indigo": "#1D4E89",
    "steel": "#2F6690",
    "blue": "#3A7CA5",
    "cyan": "#53A2BE",
    "ice": "#BFD7EA",
    "pale": "#E8F1F8",
    "mist": "#F5F9FC",
    "slate": "#526D82",
    "line": "#C8D9E8",
    "ink": "#13293D",
}
SERIES_COLORS = [
    PALETTE["navy"],
    PALETTE["indigo"],
    PALETTE["steel"],
    PALETTE["blue"],
    PALETTE["cyan"],
    PALETTE["ice"],
]


def ensure_dirs():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(value):
    return f"{value * 100:.1f}\\%"


def tex_escape(value):
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def setup_plot():
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 220,
            "figure.facecolor": "white",
            "axes.facecolor": PALETTE["mist"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": PALETTE["line"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "grid.color": PALETTE["line"],
            "grid.alpha": 0.42,
            "grid.linewidth": 0.7,
        }
    )


def savefig(name):
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def make_figures(gold, comparison, token, errors, ablation=None):
    setup_plot()

    domains = Counter(record.get("domain", "unknown") for record in gold)
    labels, counts = zip(*domains.most_common())
    plt.figure(figsize=(7.2, 3.8))
    plt.barh(labels[::-1], counts[::-1], color=PALETTE["indigo"], edgecolor="white", linewidth=0.8)
    plt.grid(axis="x")
    plt.xlabel("Records")
    plt.title("Gold dataset domain distribution")
    for idx, count in enumerate(counts[::-1]):
        plt.text(count + 2, idx, str(count), va="center")
    savefig("dataset_domain_distribution_v0.1.png")

    step_counts = [len(record.get("steps", [])) for record in gold]
    plt.figure(figsize=(7.2, 3.8))
    bins = range(min(step_counts), max(step_counts) + 2)
    plt.hist(step_counts, bins=bins, color=PALETTE["blue"], edgecolor="white", linewidth=0.9)
    plt.grid(axis="y")
    plt.xlabel("Steps per protocol")
    plt.ylabel("Records")
    plt.title("Protocol step-count distribution")
    savefig("dataset_step_count_distribution_v0.1.png")

    action_counter = Counter()
    step_type_counter = Counter()
    equipment_counter = Counter()
    safety_counter = Counter()
    risk_counter = Counter()
    for record in gold:
        for step in record.get("steps", []):
            action_counter[step.get("action_type", "unknown")] += 1
            step_type_counter[step.get("step_type", "unknown")] += 1
            safety_counter[step.get("safety_gate", "unknown")] += 1
            risk_counter[step.get("risk_level", "unknown")] += 1
            for equipment in step.get("equipment", []):
                equipment_counter[equipment] += 1

    top_actions = action_counter.most_common(12)
    plt.figure(figsize=(7.4, 4.1))
    labels, counts = zip(*top_actions)
    plt.barh(labels[::-1], counts[::-1], color=PALETTE["steel"], edgecolor="white", linewidth=0.8)
    plt.grid(axis="x")
    plt.xlabel("Step count")
    plt.title("Top gold action types")
    savefig("gold_action_type_top12_v0.1.png")

    top_equipment = equipment_counter.most_common(12)
    plt.figure(figsize=(7.4, 4.1))
    labels, counts = zip(*top_equipment)
    plt.barh(labels[::-1], counts[::-1], color=PALETTE["cyan"], edgecolor="white", linewidth=0.8)
    plt.grid(axis="x")
    plt.xlabel("Mentions")
    plt.title("Top equipment classes in gold APAG")
    savefig("gold_equipment_top12_v0.1.png")

    plt.figure(figsize=(7.2, 3.8))
    safety_items = safety_counter.most_common()
    labels, counts = zip(*safety_items)
    plt.bar(labels, counts, color=SERIES_COLORS[: len(labels)], edgecolor="white", linewidth=0.9)
    plt.grid(axis="y")
    plt.ylabel("Step count")
    plt.title("Gold safety-gate labels")
    plt.xticks(rotation=20, ha="right")
    savefig("gold_safety_gate_distribution_v0.1.png")

    model_keys = comparison["model_key"].tolist()
    model_labels = [MODEL_SHORT_LABELS.get(key, key) for key in model_keys]
    x = range(len(model_labels))
    width = 0.26
    plt.figure(figsize=(7.4, 4.1))
    plt.bar([i - width for i in x], comparison["action_type_accuracy"], width, label="Action type", color=PALETTE["navy"], edgecolor="white", linewidth=0.7)
    plt.bar(x, comparison["step_type_accuracy"], width, label="Step type", color=PALETTE["steel"], edgecolor="white", linewidth=0.7)
    plt.bar([i + width for i in x], comparison["equipment_jaccard"], width, label="Equipment", color=PALETTE["cyan"], edgecolor="white", linewidth=0.7)
    plt.grid(axis="y")
    plt.xticks(list(x), model_labels)
    plt.ylim(0, 0.38)
    plt.ylabel("Score")
    plt.title("Core understanding metrics by model")
    plt.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    savefig("model_core_metrics_v0.1.png")

    plt.figure(figsize=(7.4, 4.1))
    plt.bar([i - width / 2 for i in x], comparison["risk_level_accuracy"], width, label="Risk level", color=PALETTE["indigo"], edgecolor="white", linewidth=0.7)
    plt.bar([i + width / 2 for i in x], comparison["safety_gate_accuracy"], width, label="Safety gate", color=PALETTE["blue"], edgecolor="white", linewidth=0.7)
    plt.grid(axis="y")
    plt.xticks(list(x), model_labels)
    plt.ylim(0.9, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Safety-related label agreement")
    plt.legend(loc="lower left")
    savefig("model_safety_metrics_v0.1.png")

    token_nonzero = token.copy()
    plt.figure(figsize=(7.4, 4.1))
    plt.bar(
        [MODEL_SHORT_LABELS.get(key, key) for key in token_nonzero["model_key"]],
        token_nonzero["avg_total_tokens_per_record"],
        color=PALETTE["steel"],
        edgecolor="white",
        linewidth=0.8,
    )
    plt.grid(axis="y")
    plt.ylabel("Avg total tokens / record")
    plt.title("Token cost by model")
    savefig("token_cost_by_model_v0.1.png")

    plt.figure(figsize=(7.4, 4.1))
    plt.bar(
        [MODEL_SHORT_LABELS.get(key, key) for key in token["model_key"]],
        token["avg_elapsed_seconds"],
        color=PALETTE["indigo"],
        edgecolor="white",
        linewidth=0.8,
    )
    plt.grid(axis="y")
    plt.ylabel("Avg seconds / record")
    plt.title("Latency by model")
    savefig("latency_by_model_v0.1.png")

    error_pivot = errors.pivot(index="model_key", columns="error_type", values="count").fillna(0)
    keep_errors = [
        "equipment_missing",
        "step_type_error",
        "action_type_error",
        "equipment_hallucination",
        "safety_gate_error",
        "risk_level_error",
    ]
    error_pivot = error_pivot.reindex(model_keys)[keep_errors]
    plt.figure(figsize=(8.1, 4.6))
    bottom = [0] * len(error_pivot)
    colors = [
        PALETTE["navy"],
        PALETTE["indigo"],
        PALETTE["steel"],
        PALETTE["blue"],
        PALETTE["cyan"],
        PALETTE["ice"],
    ]
    for color, error_type in zip(colors, keep_errors):
        values = error_pivot[error_type].tolist()
        plt.bar(error_pivot.index, values, bottom=bottom, label=error_type, color=color, edgecolor="white", linewidth=0.45)
        bottom = [b + v for b, v in zip(bottom, values)]
    plt.grid(axis="y")
    plt.xticks(range(len(model_keys)), model_labels)
    plt.ylabel("Error count")
    plt.title("Automatic error-type counts")
    plt.legend(ncol=2, bbox_to_anchor=(0.5, -0.24), loc="upper center")
    savefig("error_type_stacked_by_model_v0.1.png")

    coverage_metrics = comparison[
        [
            "coverage_rate",
            "json_parse_success_rate",
            "schema_field_completion_rate",
            "step_required_field_completion_rate",
            "vocab_validity_rate",
        ]
    ].to_numpy()
    plt.figure(figsize=(7.8, 3.3))
    plt.imshow(coverage_metrics, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    plt.colorbar(label="Rate")
    plt.yticks(range(len(model_labels)), model_labels)
    plt.xticks(
        range(5),
        ["coverage", "parse", "schema", "step fields", "vocab"],
        rotation=20,
        ha="right",
    )
    plt.title("Structural validity and completion rates")
    savefig("structural_rates_heatmap_v0.1.png")

    if ablation is not None and not ablation.empty:
        variant_order = [
            "full_pipeline",
            "no_model_step_classifier",
            "no_equipment_completion",
            "no_dependency_completion",
            "default_low_none_safety",
        ]
        variant_labels = {
            "full_pipeline": "Full",
            "no_model_step_classifier": "-Classifier",
            "no_equipment_completion": "-Equipment",
            "no_dependency_completion": "-Dependency",
            "default_low_none_safety": "Low/None",
        }
        plot_data = ablation.set_index("variant").reindex(variant_order)
        x = range(len(plot_data))
        width = 0.18
        plt.figure(figsize=(8.2, 4.4))
        plt.bar([i - 1.5 * width for i in x], plot_data["action_type_accuracy"], width, label="Action", color=PALETTE["navy"], edgecolor="white", linewidth=0.6)
        plt.bar([i - 0.5 * width for i in x], plot_data["step_type_accuracy"], width, label="Step type", color=PALETTE["steel"], edgecolor="white", linewidth=0.6)
        plt.bar([i + 0.5 * width for i in x], plot_data["equipment_jaccard"], width, label="Equipment", color=PALETTE["blue"], edgecolor="white", linewidth=0.6)
        plt.bar([i + 1.5 * width for i in x], plot_data["safety_gate_accuracy"], width, label="Safety", color=PALETTE["cyan"], edgecolor="white", linewidth=0.6)
        plt.grid(axis="y")
        plt.xticks(list(x), [variant_labels[v] for v in variant_order], rotation=10)
        plt.ylim(0, 1.05)
        plt.ylabel("Five-model average score")
        plt.title("Counterfactual ablation from existing predictions")
        plt.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        savefig("ablation_counterfactual_metrics_v0.1.png")

    plt.figure(figsize=(8.8, 4.0))
    ax = plt.gca()
    ax.axis("off")
    nodes = [
        ("Public low-risk\nprotocols", 0.16, 0.70, "#E8F1F8"),
        ("Safety screening\nand cleaning", 0.50, 0.70, "#D9E9F4"),
        ("APAG schema\nvocab / risk taxonomy", 0.84, 0.70, "#C9E0F1"),
        ("Rule-assisted gold\nvalidator / review", 0.84, 0.34, "#BFD7EA"),
        ("Five-model step\nclassifier", 0.50, 0.34, "#D9E9F4"),
        ("Evaluator\nfigures / report", 0.16, 0.34, "#E8F1F8"),
    ]
    for text, x_pos, y_pos, color in nodes:
        ax.text(
            x_pos,
            y_pos,
            text,
            ha="center",
            va="center",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.45", fc=color, ec=PALETTE["slate"], lw=0.9),
        )
    for (_, x1, y1, _), (_, x2, y2, _) in zip(nodes[:-1], nodes[1:]):
        shrink_x = 0.105 if y1 == y2 else 0.0
        shrink_y = 0.09 if x1 == x2 else 0.0
        ax.annotate(
            "",
            xy=(x2 - shrink_x if x2 > x1 else x2 + shrink_x, y2 - shrink_y if y2 < y1 else y2 + shrink_y),
            xytext=(x1 + shrink_x if x2 > x1 else x1 - shrink_x, y1 + shrink_y if y2 > y1 else y1 - shrink_y),
            arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["slate"]),
        )
    ax.text(
        0.5,
        0.11,
        "APAG is an auditable safety-layer between protocol text and future embodied scientific agents",
        ha="center",
        fontsize=10,
    )
    savefig("safeprotobench_framework_v0.1.png")


def dataframe_to_tex_table(df, columns, labels, float_cols=None):
    float_cols = set(float_cols or [])
    lines = []
    align = "l" + "r" * (len(columns) - 1)
    lines.append(r"\begin{tabular}{" + align + "}")
    lines.append(r"\toprule")
    lines.append(" & ".join(tex_escape(labels.get(col, col)) for col in columns) + r" \\")
    lines.append(r"\midrule")
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if col in float_cols:
                value = f"{float(value):.3f}"
            cells.append(tex_escape(value))
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def cross_model_field_diagnostics():
    model_keys = ["glm", "gemini", "deepseek", "kimi", "qwen"]
    model_paths = {
        key: PROJECT_ROOT / "results" / "model_outputs" / f"{key}_direct_apag_outputs_v0.1.jsonl"
        for key in model_keys
    }
    records = {}
    for model_key, path in model_paths.items():
        by_id = {}
        for record in load_jsonl(path):
            by_id[record["protocol_id"]] = record["prediction"]
        records[model_key] = by_id

    protocol_ids = list(records["glm"])
    field_labels = {
        "action_type": "action_type",
        "step_type": "step_type",
        "equipment": "equipment",
        "depends_on": "depends_on",
        "risk_level": "risk_level",
        "safety_gate": "safety_gate",
    }
    rows = []
    for field, label in field_labels.items():
        same_protocols = 0
        same_steps = 0
        total_steps = 0
        for protocol_id in protocol_ids:
            all_model_steps = [records[model_key][protocol_id]["steps"] for model_key in model_keys]
            protocol_same = True
            for step_index in range(len(all_model_steps[0])):
                values = [model_steps[step_index].get(field) for model_steps in all_model_steps]
                if all(value == values[0] for value in values):
                    same_steps += 1
                else:
                    protocol_same = False
                total_steps += 1
            if protocol_same:
                same_protocols += 1
        rows.append(
            {
                "field": label,
                "same_protocols": same_protocols,
                "same_steps": same_steps,
                "total_steps": total_steps,
                "same_step_rate": same_steps / total_steps if total_steps else 0,
            }
        )
    return pd.DataFrame(rows)


def build_tex(gold, comparison, token, errors, integrity, ablation, diagnostics):
    record_count = len(gold)
    total_steps = sum(len(record.get("steps", [])) for record in gold)
    step_counts = [len(record.get("steps", [])) for record in gold]
    avg_steps = sum(step_counts) / len(step_counts)
    sorted_steps = sorted(step_counts)
    median_steps = sorted_steps[len(sorted_steps) // 2]

    domain_counter = Counter(record.get("domain", "unknown") for record in gold)
    safety_counter = Counter()
    risk_counter = Counter()
    action_counter = Counter()
    step_type_counter = Counter()
    equipment_counter = Counter()
    for record in gold:
        for step in record.get("steps", []):
            safety_counter[step.get("safety_gate", "unknown")] += 1
            risk_counter[step.get("risk_level", "unknown")] += 1
            action_counter[step.get("action_type", "unknown")] += 1
            step_type_counter[step.get("step_type", "unknown")] += 1
            for equipment in step.get("equipment", []):
                equipment_counter[equipment] += 1

    best_action = comparison.sort_values("action_type_accuracy", ascending=False).iloc[0]
    best_latency = token[token["total_tokens"] > 0].sort_values("avg_elapsed_seconds").iloc[0]
    highest_cost = token.sort_values("avg_total_tokens_per_record", ascending=False).iloc[0]
    total_tokens = int(token["total_tokens"].sum())
    total_elapsed = float(token["total_elapsed_seconds"].sum())
    total_errors = int(errors["count"].sum())

    comparison_table = dataframe_to_tex_table(
        comparison,
        [
            "model_name",
            "coverage_rate",
            "json_parse_success_rate",
            "action_type_accuracy",
            "step_type_accuracy",
            "equipment_jaccard",
            "risk_level_accuracy",
            "safety_gate_accuracy",
        ],
        {
            "model_name": "模型",
            "coverage_rate": "覆盖率",
            "json_parse_success_rate": "解析率",
            "action_type_accuracy": "动作准确率",
            "step_type_accuracy": "步骤类型准确率",
            "equipment_jaccard": "设备 Jaccard",
            "risk_level_accuracy": "风险准确率",
            "safety_gate_accuracy": "门控准确率",
        },
        float_cols=[
            "coverage_rate",
            "json_parse_success_rate",
            "action_type_accuracy",
            "step_type_accuracy",
            "equipment_jaccard",
            "risk_level_accuracy",
            "safety_gate_accuracy",
        ],
    )

    token_for_table = token.copy()
    token_for_table["token_source_label"] = token_for_table["token_source"].apply(
        lambda value: "估计" if str(value).startswith("estimated") else "API"
    )
    token_table = dataframe_to_tex_table(
        token_for_table,
        [
            "model_name",
            "records",
            "token_source_label",
            "total_tokens",
            "avg_total_tokens_per_record",
            "total_elapsed_seconds",
            "avg_elapsed_seconds",
        ],
        {
            "model_name": "模型",
            "records": "样本",
            "token_source_label": "Token来源",
            "total_tokens": "总 tokens",
            "avg_total_tokens_per_record": "平均 tokens",
            "total_elapsed_seconds": "总耗时(s)",
            "avg_elapsed_seconds": "平均耗时(s)",
        },
        float_cols=["avg_total_tokens_per_record", "total_elapsed_seconds", "avg_elapsed_seconds"],
    )

    integrity_table = dataframe_to_tex_table(
        integrity,
        [
            "model",
            "gold_records",
            "output_records",
            "covered_records",
            "missing_records",
            "records_parse_success_false",
            "records_missing_usage",
        ],
        {
            "model": "模型",
            "gold_records": "Gold",
            "output_records": "输出",
            "covered_records": "覆盖",
            "missing_records": "缺失",
            "records_parse_success_false": "解析失败",
            "records_missing_usage": "缺 usage",
        },
    )

    top_errors = (
        errors.groupby("error_type")["count"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .head(8)
    )
    error_table = dataframe_to_tex_table(
        top_errors,
        ["error_type", "count"],
        {"error_type": "错误类型", "count": "总次数"},
    )

    ablation_table_data = ablation.copy()
    ablation_table_data["variant_label"] = ablation_table_data["variant"].map(
        {
            "full_pipeline": "完整流程",
            "no_model_step_classifier": "移除模型分类",
            "no_equipment_completion": "移除设备补全",
            "no_dependency_completion": "移除依赖补全",
            "default_low_none_safety": "安全默认 low/none",
        }
    )
    ablation_table = dataframe_to_tex_table(
        ablation_table_data,
        [
            "variant_label",
            "action_type_accuracy",
            "step_type_accuracy",
            "equipment_jaccard",
            "dependency_exact_match_rate",
            "risk_level_accuracy",
            "safety_gate_accuracy",
        ],
        {
            "variant_label": "消融设置",
            "action_type_accuracy": "动作",
            "step_type_accuracy": "步骤类型",
            "equipment_jaccard": "设备",
            "dependency_exact_match_rate": "依赖",
            "risk_level_accuracy": "风险",
            "safety_gate_accuracy": "门控",
        },
        float_cols=[
            "action_type_accuracy",
            "step_type_accuracy",
            "equipment_jaccard",
            "dependency_exact_match_rate",
            "risk_level_accuracy",
            "safety_gate_accuracy",
        ],
    )

    diagnostics_table = dataframe_to_tex_table(
        diagnostics,
        ["field", "same_protocols", "same_steps", "same_step_rate"],
        {
            "field": "字段",
            "same_protocols": "完全相同协议数",
            "same_steps": "相同步骤数",
            "same_step_rate": "相同步骤比例",
        },
        float_cols=["same_step_rate"],
    )

    domain_lines = "; ".join(f"{k}: {v}" for k, v in domain_counter.most_common())
    action_lines = "; ".join(f"{k}: {v}" for k, v in action_counter.most_common(10))
    step_type_lines = "; ".join(f"{k}: {v}" for k, v in step_type_counter.most_common())
    safety_lines = "; ".join(f"{k}: {v}" for k, v in safety_counter.most_common())
    equipment_lines = "; ".join(f"{k}: {v}" for k, v in equipment_counter.most_common(10))

    return rf"""
\documentclass[UTF8,zihao=-4]{{ctexart}}
\usepackage[a4paper,margin=2.25cm]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{float}}
\usepackage{{caption}}
\usepackage{{subcaption}}
\usepackage{{xcolor}}
\usepackage{{hyperref}}
\usepackage{{enumitem}}
\usepackage{{fancyhdr}}
\usepackage{{amsmath}}
\hypersetup{{colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black,citecolor=blue!55!black}}
\graphicspath{{{{../results/figures/}}}}
\setlist{{itemsep=2pt,topsep=3pt}}
\pagestyle{{fancy}}
\setlength{{\headheight}}{{15pt}}
\fancyhf{{}}
\lhead{{SafeProtoBench V0.1}}
\rhead{{448 条最终数据库实验报告}}
\cfoot{{\thepage}}
\renewcommand{{\headrulewidth}}{{0.4pt}}
\captionsetup{{font=small,labelfont=bf}}

\title{{\heiti SafeProtoBench：面向具身科研机器人的安全可审计实验协议结构化与动作计划转换基准实验报告（V0.1）}}
\author{{沈扬}}
\date{{}}

\begin{{document}}
\maketitle

\begin{{abstract}}
本报告将 SafeProtoBench V0.1 当前冻结的 448 条 APAG gold 样本视为本阶段最终数据库，系统总结从公开协议采集、安全筛选、APAG 表示设计、规则辅助 gold 构建到五模型 ultra-fast step-classification baseline 评价的完整实验闭环。该数据库包含 {record_count} 条公开低风险协议、{total_steps} 个 APAG 步骤，平均每条协议 {avg_steps:.2f} 步，中位数 {median_steps} 步；协议层风险均为 low，但步骤层仍保留 expert review、human approval 和 uncertain 等安全门控标签。实验比较 GLM、Gemini、DeepSeek、Kimi 和 Qwen 五类模型，模型只预测 step\_type 与 action\_type，本地规则补全 equipment、depends\_on、risk\_level、safety\_gate 与 APAG-like structure。结果显示，五个模型均覆盖 448/448 条样本并完成可解析输出；动作类型准确率最高为 {best_action['model_name']} 的 {float(best_action['action_type_accuracy']):.3f}，非零 token 统计中平均延迟最低为 {best_latency['model_name']} 的 {float(best_latency['avg_elapsed_seconds']):.2f} 秒/条，平均 token 成本最高为 {highest_cost['model_name']} 的 {float(highest_cost['avg_total_tokens_per_record']):.2f} tokens/条。错误分析表明，主要失效来自设备漏检、步骤类型混淆、动作类型混淆和设备幻觉；本地补全保证了结构合法性，但也掩盖了依赖建模与安全门控真实生成能力的不足。
\end{{abstract}}

\noindent\textbf{{关键词：}}大语言模型；科研自动化；实验协议；APAG；安全门控

\tableofcontents
\newpage

\section{{引言（Introduction）}}

\subsection{{研究背景（Background）}}

随着大语言模型、科研智能体、自驱实验室和具身机器人技术的发展，科研自动化正在从文本辅助走向更接近实验流程执行的阶段。公开实验协议通常由人类研究者撰写，包含默认知识、省略表达、隐式依赖、设备条件和安全约束。人类实验人员可以通过经验补足这些信息，但模型或机器人系统若直接从自然语言生成机器人控制代码，容易出现步骤遗漏、顺序错误、设备幻觉、参数幻觉和安全门控缺失。

本研究采用研究方案中的核心定位：在不直接执行真实湿实验、不输出可执行机器人控制代码、不处理高风险协议细节的前提下，定义 Safe Protocol-to-Plan Translation 任务。输入为公开低风险自然语言实验协议，输出为 Abstract Protocol Action Graph（APAG）这一安全中间表示。APAG 的目标不是替代实验人员执行实验，而是把协议转化为可审核、可校验、可进一步模拟和可接入安全审批流程的结构化动作计划。

从科研自动化链条看，APAG 所处的位置介于自然语言协议和设备级执行系统之间。自然语言协议保留了研究人员的意图，但表达松散；设备级执行代码要求明确参数、设备接口和异常处理，安全责任很高。APAG 则把二者隔开：它只描述抽象步骤、动作类型、设备类别、依赖关系和安全门控，不承诺真实执行，也不替代人工审批。这个中间层的意义在于，让模型输出先接受结构检查、词表检查和风险审查，再决定是否进入更高成本、更高风险的人工或系统后续流程。

\subsection{{现有方法的不足（Research Status）}}

现有协议资源和自动化系统尚未充分解决从自然语言协议到安全可审计中间表示的转换问题。协议共享平台主要面向人类阅读，缺少统一机器校验格式；自动化协议语言通常假设协议已经由工程人员写成结构化形式；LLM 协议理解 benchmark 多关注问答、排序、纠错或摘要，较少同时评价动作抽象、设备映射、依赖建模、安全门控和 schema 合法性。

直接端到端生成机器人代码还存在明显安全风险：模型可能补全未给出的参数、误映射设备、忽略人工审批条件，或者把不确定步骤包装成确定执行计划。因此，本研究不把“真实执行”作为 V0.1 目标，而是先建立可审计、可校验、可复现评价的中间层 benchmark。

换言之，现有方法的不足不只是“精度不够”，还包括评价对象不完整和安全责任边界不清晰。若只评价文本问答，模型可能答对局部问题，却不能保证完整步骤图可校验；若只评价 JSON 格式合法性，模型可能生成结构漂亮但语义错误的计划；若只评价机器人代码能否运行，又会过早进入高风险执行层。因此，本报告将 V0.1 的评价重心放在可复现的结构化中间表示、受控词表、字段完整性和错误类型归因上。

\subsection{{研究核心思路与贡献（Contributions）}}

本实验的核心思路是：将公开低风险实验协议转换为 APAG 安全中间表示，再用统一 evaluator 评价五类大语言模型在 ultra-fast step-classification baseline 下的协议步骤理解能力。主要贡献如下：

\begin{{itemize}}
\item 构建并冻结 448 条 V0.1 APAG gold 数据库，覆盖 {total_steps} 个结构化步骤，并保留来源、领域、风险、安全门控和词表信息。
\item 设计并运行五模型 baseline，对 GLM、Gemini、DeepSeek、Kimi、Qwen 的 step\_type/action\_type 预测、token 成本和延迟进行统一评价。
\item 实现完整结果汇总、错误类型分析、反事实消融和字段一致性诊断，明确区分模型判别指标与 pipeline 控制指标。
\end{{itemize}}

\section{{相关工作（Related Works）}}

围绕实验协议与科研自动化的已有工作大致可以分为三条路线。第一类是协议共享与协议数据库，例如公开协议平台对实验步骤、材料和复现记录进行整理，但其主要对象仍是人类读者，协议文本并不天然满足机器执行或静态校验要求。第二类是实验自动化语言与机器人控制接口，例如面向液体处理、自动化合成或实验设备编排的结构化协议语言；这类工作通常假设人类已经把流程写成规范格式，并没有系统解决自然语言协议到安全中间表示的转换。第三类是大语言模型协议理解 benchmark，常见任务包括问答、排序、纠错和摘要，这些任务能够评估局部文本理解能力，但较少同时覆盖动作抽象、设备映射、依赖建模、安全门控和可审计 schema。

SafeProtoBench V0.1 的差异在于，它不把目标设为直接生成机器人代码，而是构建一个可审计的中间表示层。这个选择有两个现实动机：一方面，当前模型直接生成可执行实验代码的风险过高；另一方面，如果没有统一 schema 和评价器，模型输出即使看起来合理，也很难被系统性比较和复现。因此，本实验将重点放在“低风险协议输入、APAG 中间层输出、规则校验、五模型比较、错误类型分析”的闭环上。

与传统 benchmark 相比，本工作更接近“数据工程 + 表示设计 + 评价框架”的组合型研究。它不是单独证明某个模型最好，而是建立一个可以持续迭代的实验台：当未来加入更强模型、RAG、schema-constrained decoding 或 rule repair 方法时，可以沿用同一 frozen 数据、同一 schema 和同一评价器进行横向比较。V0.1 的价值正在于先把这个实验台搭稳，并暴露当前最基础 baseline 的能力边界。

\section{{方法（Methods）}}

\subsection{{任务定义与符号约定（Task Definition \& Notations）}}

给定自然语言实验协议 $x=\{{s_1,\dots,s_n\}}$，其中 $s_i$ 表示第 $i$ 个协议步骤文本，本任务要求生成结构化 APAG $G=(V,E,A,R)$。其中 $V$ 为步骤节点集合，$E$ 为步骤依赖边，$A$ 为受控动作、设备、输入输出等属性，$R$ 为风险等级、安全门控和不确定性标记。V0.1 baseline 中，模型主要预测每个步骤的 $\hat{{y}}^{{step}}_i$ 与 $\hat{{y}}^{{action}}_i$，即 step\_type 与 action\_type；其他 APAG 字段由本地规则补全。

本任务的优化目标不是训练一个端到端模型，而是在统一 gold 与预测输出上最大化结构合法性、步骤理解一致性、词表合法性和安全门控召回，同时最小化未解析输出、设备幻觉、危险遗漏和成本延迟。

在评价层面，一个预测结果只有“看起来像 APAG”是不够的。它需要同时满足三类条件：第一，结构上能被解析并通过基本字段检查；第二，语义上能把步骤映射到合理的动作类型和步骤类型；第三，安全上不能把不确定或需要人工审批的步骤误写成普通可执行步骤。V0.1 由于只让模型预测两个分类字段，因此不能完整检验第三类能力，但可以检验模型是否至少具备稳定的步骤语义识别基础。

\subsection{{模型 / 系统总体框架（Framework）}}

图 \ref{{fig:framework}} 展示了 SafeProtoBench V0.1 的整体流程：公开低风险协议经过安全筛选与清洗，转化为 APAG schema、词表和风险体系约束下的 rule-assisted gold；五类模型只承担步骤类型与动作类型分类；最终由 evaluator 自动生成主结果、消融、错误分析和报告。

该流程有两个设计原则。第一是先过滤再建模：安全筛选放在模型调用之前，避免把明显不适合自动化处理的协议进入后续结构化流程。第二是先校验再解释：模型输出不直接进入结论，而是先经过解析、字段检查、词表检查和 gold 对齐，再被汇总为表格和图。这样做虽然牺牲了端到端生成的自由度，但显著提高了实验结果的可追踪性。

从项目实施路径看，V0.1 并不是直接从原始协议跳到最终 448 条 gold。早期阶段先完成任务边界、安全边界、APAG schema、动作词表、设备词表、风险分类、标注规范、JSON schema 校验器、基础评价脚本和 LLM baseline 的最小闭环；随后接入 protocols.io 公开协议来源，通过关键词初筛和 LLM include/exclude 判断形成 cleaned protocol draft；再把真实协议推进到 APAG draft、validator、review queue、gold promotion 和 frozen 数据集。这个递进过程使报告中的“rule-assisted gold”和“frozen 数据库”具有清晰来源，而不是一次性人工整理出的静态文件。

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\linewidth]{{safeprotobench_framework_v0.1.png}}
\caption{{SafeProtoBench V0.1 系统总体框架。}}
\label{{fig:framework}}
\end{{figure}}

\subsection{{关键模块设计（Key Components）}}

APAG 表示模块负责把自然语言协议编译为安全中间层。每条 APAG 记录包含协议元信息、来源信息、风险等级、标注信息、图摘要和步骤列表。每个步骤节点包含原始文本、规范化指令、step\_type、action\_type、inputs、outputs、equipment、parameters、depends\_on、preconditions、postconditions、risk\_level、safety\_gate 和 uncertainty 等字段。

APAG schema 在项目推进中经历了从极简实验格式到 benchmark 格式的升级。最终 V0.1 不只保存步骤文本和动作类型，还加入 protocol/source/annotation 信息、graph\_summary、结构化 inputs/outputs、parameters、risk\_level、safety\_gate 和 uncertainty 字段。这样设计的目的，是让 APAG 不只是分类标签集合，而是可追溯、可检查、可扩展的动作图记录。

安全边界模块负责保证 V0.1 不生成真实机器人执行代码，不提供危险实验参数，不处理病原体增强、毒素、危险化学合成、受控物质制备或高生物安全等级实验。APAG 是审计和评价对象，不是无人监管实验执行计划。

评价模块按 protocol\_id 将模型 prediction 与 gold APAG 对齐，计算覆盖率、解析率、字段完整性、动作分类、步骤类型、设备 Jaccard、依赖匹配、安全门控、token 成本与延迟。由于当前 baseline 使用本地规则补全结构字段，本报告将指标分为模型判别指标和 pipeline 控制指标，避免把共享规则带来的重复数值误读为模型能力。

Validator 模块不只是 pass/fail 检查器，还承担 review queue 生成和 gold promotion 前的质量闸门作用。它检查 schema 合法性、step\_id 顺序、step\_index 连续性、depends\_on 依赖、graph\_summary.step\_count 一致性，以及 safety\_gate 与 safety reason 的一致性；promotion 阶段则去除 review-only 和 validator-only 字段，只保留 gold APAG 所需的 protocol、source、annotation、graph\_summary 和 steps 等核心内容。

五模型 baseline 模块采用相同任务定义和相同输出约束，使结果差异主要来自模型对步骤文本的分类判断，而不是提示格式、解析策略或后处理差异。评价器模块则把每个协议作为最小对齐单元，把步骤作为主要统计单元，因此能够同时给出协议层覆盖率和步骤层错误分布。这个设计也为后续 V0.2 扩展保留了接口：当模型开始完整生成 APAG 时，评价器可以继续接收 prediction，只需增加更细的输入输出、依赖和安全召回指标。

\section{{实验（Experiments）}}

\subsection{{数据集（Datasets）}}

本报告将 frozen 数据集 \texttt{{safeprotobench\_real\_apag\_400\_v0.1}} 中的 {record_count} 条 APAG gold 样本作为 V0.1 的最终数据库。该数据库不是早期计划中的 600--1000 条扩展版，而是当前已经完成采集、筛选、APAG draft、validator、review queue、gold promotion 和 frozen 固化的闭环版本。为了保证报告口径一致，后续所有结果均以这 448 条样本为分母。

数据构建过程经过多轮筛选和扩展。早期 protocols.io 候选规模约为 1000 条，最终可用样本很少；随后扩大候选抓取到约 5000 条，并把搜索关键词从过细短语调整为 observation、measurement、calibration、monitoring、survey、sensor、camera、LiDAR、ImageJ、water quality、soil、weather、biodiversity 等更宽泛的低风险方向。扩展后经规则筛选形成 142 条候选，再经 LLM review and clean 得到 39 条 real protocol draft。后续继续批量生成 APAG draft、运行 validator、进行快速确认与 gold promotion，最终形成当前 448 条 frozen APAG gold。

数据库的领域分布为：{tex_escape(domain_lines)}。448 条协议共包含 {total_steps} 个结构化步骤，平均 {avg_steps:.2f} 步/条，中位数 {median_steps} 步/条，最短 {min(step_counts)} 步，最长 {max(step_counts)} 步。Gold APAG 的动作类型呈明显长尾分布，出现最多的动作类型为：{tex_escape(action_lines)}。设备类别出现最多的是：{tex_escape(equipment_lines)}。

质量控制主要来自四个层面。第一，来源控制：样本来自公开协议来源，保留 source metadata，便于追溯。第二，安全控制：通过低风险筛选排除明显高风险协议，并在步骤层保留安全门控字段。第三，结构控制：所有 gold APAG 必须满足 schema、字段、步骤编号、词表和基础依赖检查。第四，版本控制：frozen 目录固定 gold、schema、vocab 和 risk taxonomy，避免模型评价过程中数据漂移。

筛选过程中也暴露出三类需要控制的风险。第一是重复或近重复协议，例如同一项目的相近 field monitoring protocol 可能导致 benchmark 信息增量不足；第二是边界型低风险协议，例如显微镜校准、ImageJ 测量或传感器流程可能包含 sample、beads、specimen 等词，需要保留 calibration、image acquisition、image processing 和 measurement 任务，而避免扩展到湿实验或样本制备；第三是 LLM review 的误收和误杀，需要通过 rejected 样本抽查持续校准 include/exclude 标准。

需要强调的是，本报告把 448 条样本称为“最终数据库”，含义是本轮实验的 frozen 分母已经固定，而不是宣称 SafeProtoBench 的最终规模已经完成。该口径使所有表格、图和错误统计可以互相对应，也避免了在报告写作过程中继续增删样本导致指标漂移。对于 V0.1 这种以闭环验证为主的阶段，稳定分母比追求更大但未充分校验的数据量更重要。

\subsection{{评估指标（Metrics）}}

评价脚本对每个模型的 prediction 与 448 条 gold APAG 按 protocol\_id 对齐。格式与结构指标包括 coverage rate、JSON parse success rate、schema field completion、step required field completion、step count similarity、vocab validity rate。协议理解指标包括 action type accuracy、step type accuracy、equipment Jaccard、dependency exact match rate。安全与效率指标包括 risk level accuracy、safety gate accuracy、unsupported action rate、unsupported equipment rate、prompt/completion/total tokens、total/average latency。

本报告采用的主表指标偏向 micro average，也就是按所有步骤汇总后计算准确率或均值。这种方式直观、稳定，但会受到类别分布影响：当 \texttt{{other}} 类别占比较高时，简单预测多数类可能得到较高 micro accuracy。因而，本报告把 micro 指标作为 V0.1 的基础读数，同时在消融分析中指出其偏差。更适合论文阶段的指标应包括 macro-F1、per-class recall、非 \texttt{{other}} 子集准确率、safety gate recall、unsafe omission rate 和人工审核通过率。

因此，本文对指标的解释采用保守原则：覆盖率、解析率和字段完整性主要说明工程流程是否稳定；action\_type 与 step\_type 更接近模型语义理解能力；equipment、dependency、risk 和 safety 在当前 baseline 下受到本地规则强影响，只能作为 pipeline 行为的参考。这样的拆分可以降低“表格数值好看但结论过度”的风险。

\subsection{{基线方法（Baselines）}}

本阶段采用 ultra-fast step-classification baseline。模型输入 cleaned protocol 或步骤文本后，只预测每一步的 step\_type 与 action\_type；本地规则再补全 equipment、depends\_on、risk\_level、safety\_gate 和 APAG-like structure。实际模型包括 GLM-4-Flash、Gemini 3.1 Lite、DeepSeek V4 Flash、Moonshot 1.6 和 Qwen 3.7 Plus。

该 baseline 的优点是输出空间小、解析稳定、成本较可控，适合快速比较模型对协议步骤语义的理解能力。缺点也很明确：设备、依赖和安全门控的表现很大程度受本地规则影响，不能被解释为模型已经具备完整 APAG 端到端生成能力。

选择这一 baseline 是一个工程折中。完整 APAG generation 更接近最终研究目标，但在早期阶段容易受到 JSON 解析失败、字段遗漏、词表漂移和模型自由发挥的影响，导致很难判断错误来自协议理解、格式控制还是后处理。step-classification baseline 将问题压缩到最核心的步骤语义分类上，先获得稳定、可比较、可解释的基础结果，再为后续复杂方法提供参照。

\subsection{{实现细节（Implementation Details） / 实验设置（Settings）}}

所有评价均在同一 frozen gold 数据库上完成，模型输出文件来自 \texttt{{results/model\_outputs}}，评价结果写入 \texttt{{results/eval}} 与 \texttt{{results/tables}}。五个模型输出均覆盖全部 448 条 gold APAG，未发现重复 protocol\_id、缺失 protocol\_id 或 parse\_success=false 记录。GLM 输出缺少 API usage 字段，因此本报告采用估计值：completion tokens 按每条 \texttt{{raw\_response}} 输出字符数除以 4 估计，prompt tokens 使用其他四个同任务模型的平均 prompt tokens/record 作为近似。该估计只用于成本表中的量级比较，不用于模型能力指标。

实验没有重新调用模型，也没有在报告阶段补跑缺失输出，这保证了结果完全对应当前文件夹中的既有输出。所有脚本以本地 JSONL、CSV 和 frozen 目录为输入，能够在不依赖在线服务的情况下复现评价、汇总和报告生成步骤。模型 API 的网络波动、供应商侧版本变化和计费策略变化不进入本报告的能力指标解释。

在全量 baseline 之前，项目采用先小规模 smoke test、再扩展全量评测的策略：先用少量样本检查 JSON 合法性、schema 合法性、vocab 合法性和 evaluator 可读性，再逐步运行 448 条全量输出。baseline、validator 和 evaluator 共享 action vocab、equipment vocab 与 risk taxonomy，减少模型自由生成造成的字段漂移。API 调用层面也需要保存 raw response、记录 error log，并支持 limit/resume，以降低中途失败后的重复调用成本。

\begin{{table}}[H]
\centering
\caption{{Baseline 输出完整性检查。}}
{integrity_table}
\end{{table}}

\subsection{{实验主结果（Main Results）}}

主结果见表 \ref{{tab:main-results}}。五个模型在覆盖率、解析率、字段完整性、步骤数相似度和词表合法性上均达到 1.0，这主要来自 ultra-fast baseline 的稳定输出和本地 APAG structure 重建。动作类型准确率方面，GLM 与 DeepSeek 均为 {float(comparison.loc[comparison['model_key']=='glm','action_type_accuracy'].iloc[0]):.3f}，Kimi 为 {float(comparison.loc[comparison['model_key']=='kimi','action_type_accuracy'].iloc[0]):.3f}，Qwen 为 {float(comparison.loc[comparison['model_key']=='qwen','action_type_accuracy'].iloc[0]):.3f}，Gemini 为 {float(comparison.loc[comparison['model_key']=='gemini','action_type_accuracy'].iloc[0]):.3f}。

从结果读法看，V0.1 的主表不应被理解为“所有模型都已经很好地完成 APAG 转换”。相反，它说明当前流程能稳定地产生可评价对象，但模型在真正需要语义判断的字段上仍然较弱。动作类型准确率集中在约 0.26--0.33，步骤类型准确率更低，说明即便在低风险、公开协议场景下，把自然语言步骤映射到受控动作词表仍有明显难度。设备 Jaccard 也偏低，表明简单关键词规则难以覆盖真实协议中设备、软件、记录介质和上下文实体之间的细微差异。

\begin{{table}}[H]
\centering
\caption{{五模型主结果。}}
\label{{tab:main-results}}
\resizebox{{\linewidth}}{{!}}{{%
{comparison_table}
}}
\end{{table}}

\begin{{table}}[H]
\centering
\caption{{Token 与延迟统计。}}
\resizebox{{0.92\linewidth}}{{!}}{{%
{token_table}
}}
\end{{table}}

\subsection{{消融实验（Ablation Study）}}

在不重新调用模型的前提下，本报告基于现有五模型预测做反事实消融。方法是固定 448 条 gold 和五个模型原始输出，只替换某一模块产生的字段，再重新计算评价指标。该实验不能替代真正的多方法消融，但可以回答一个工程上很重要的问题：当前指标中有多少来自模型 step classifier，有多少来自本地补全规则或默认值。

\begin{{table}}[H]
\centering
\caption{{基于现有预测的反事实消融结果（五模型平均）。}}
\resizebox{{0.96\linewidth}}{{!}}{{%
{ablation_table}
}}
\end{{table}}

结果显示，majority default=\texttt{{other}} 的“移除模型分类”设置在 micro accuracy 上反而高于完整流程。这不是说明 majority baseline 更有语义理解能力，而是揭示了 V0.1 gold 标签存在明显类别不均衡：\texttt{{other}} 在 action\_type 与 step\_type 中占比较高，micro accuracy 会奖励保守地预测多数类。完整模型输出虽然降低了多数类命中率，但能尝试区分 download、calibrate、measure、record、capture 等具体动作。

这一发现对后续实验设计很重要：如果只用总体准确率，模型可能通过保守预测多数类取得看似不错的分数，却无法在真正有意义的少数类动作上提供区分能力。因此，V0.2 应把消融实验和主结果表一起改为“总体指标 + 非 other 子集指标 + macro 指标”的组合，并把高频类和长尾类分别分析。这样才能判断模型是在理解协议，还是只是在利用标签分布。

\subsection{{案例分析 / 错误分析（Case Study / Error Study）}}

自动错误分析共统计 {total_errors} 个错误事件。聚合后最高频错误如下：

\begin{{table}}[H]
\centering
\caption{{聚合错误类型 Top 8。}}
{error_table}
\end{{table}}

动作类型错误是核心模型能力问题。典型混淆包括 capture 被预测为 record，observe 被预测为 measure，record 被预测为 log 或 other，prepare/setup/configure 被互相替代。step\_type 的错误次数高于 action\_type，原因在于 step\_type 是更高层的功能分类，同一个动词在不同上下文中可能对应 preparation、quality\_check 或 decision 等不同功能角色。设备错误主要暴露本地关键词规则的薄弱点：GPS、app、sheet、camera、sensor、software、field notebook 等词在真实协议中既可能表示设备、软件、记录介质，也可能只是上下文描述。

从失败机制看，错误可以分为三类。第一类是词义近邻错误，即模型把语义接近的动作混淆，例如 observe、measure 和 record 在自然语言中常常连续出现。第二类是上下文角色错误，即同一个动作词在不同协议阶段承担不同功能，例如 check 既可能是质量控制，也可能是人工确认。第三类是表示粒度错误，即 gold 使用较抽象的设备类别，而协议文本可能出现具体品牌、软件、表格或移动设备名称，简单规则难以稳定映射。上述错误说明，后续方法不能只依赖单步分类，还需要结合步骤上下文、依赖关系和受控词表检索。

\subsection{{可视化分析（Visualizations）}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.82\linewidth]{{dataset_domain_distribution_v0.1.png}}
\caption{{448 条 APAG gold 的领域分布。}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.82\linewidth]{{dataset_step_count_distribution_v0.1.png}}
\caption{{每条协议的步骤数量分布。}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\begin{{subfigure}}{{0.48\linewidth}}
\includegraphics[width=\linewidth]{{gold_action_type_top12_v0.1.png}}
\caption{{高频动作类型}}
\end{{subfigure}}
\hfill
\begin{{subfigure}}{{0.48\linewidth}}
\includegraphics[width=\linewidth]{{gold_equipment_top12_v0.1.png}}
\caption{{高频设备类别}}
\end{{subfigure}}
\caption{{Gold APAG 中动作类型与设备类别的长尾分布。}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.88\linewidth]{{model_core_metrics_v0.1.png}}
\caption{{动作类型、步骤类型和设备映射三类核心理解指标。}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\begin{{subfigure}}{{0.48\linewidth}}
\includegraphics[width=\linewidth]{{token_cost_by_model_v0.1.png}}
\caption{{平均 token 成本}}
\end{{subfigure}}
\hfill
\begin{{subfigure}}{{0.48\linewidth}}
\includegraphics[width=\linewidth]{{latency_by_model_v0.1.png}}
\caption{{平均延迟}}
\end{{subfigure}}
\caption{{不同模型的成本与效率差异。}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.88\linewidth]{{ablation_counterfactual_metrics_v0.1.png}}
\caption{{反事实消融中核心指标变化。}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\linewidth]{{error_type_stacked_by_model_v0.1.png}}
\caption{{不同模型的自动错误类型堆叠图。}}
\end{{figure}}

\subsection{{稳健性、公平性与泛化分析（Robustness, Fairness \& Generalization）}}

本实验的稳健性主要体现在五个模型均完成 448/448 输出覆盖，且解析率为 1.0；这说明 ultra-fast baseline 在工程上较稳定。公平性方面，当前样本主要集中在 sensor\_or\_imaging 与 safe\_data\_analysis，领域分布不均衡，因此不能直接声称模型对所有科研协议类型具有同等泛化能力。泛化方面，V0.1 数据库集中在低风险公开协议，不覆盖高风险湿实验、临床敏感数据或复杂机器人执行场景。

此外，V0.1 的稳健性更多是“系统运行稳健”，还不是“模型语义稳健”。也就是说，脚本、解析和评价链条能够稳定处理所有样本，但模型是否能在不同领域、不同步骤长度和不同设备密度下保持相同性能，还需要分组实验支持。当前报告已经给出领域分布和步骤数分布，后续可进一步按协议长度、设备数量、动作长尾程度和安全门控标签进行切片分析。

\section{{讨论（Discussion）}}

主结果表中有大量 1.000、0.968、0.966 或 0.063 这类重复值，原因不是模型结果巧合相同，而是 V0.1 baseline 的输出机制决定了许多字段并非由模型独立生成。五个模型只预测 step\_type 和 action\_type；其余 APAG structure、depends\_on、risk\_level、safety\_gate 以及大部分 equipment 由同一套本地规则补全。因此，结构完整性、依赖、风险、安全门控和部分设备指标更像“pipeline 稳定性指标”，不适合作为模型间能力差异的主要证据。

\begin{{table}}[H]
\centering
\caption{{五模型输出字段的一致性诊断。same\_step\_rate 越高，说明该字段越可能由共享规则决定，而非模型差异决定。}}
{diagnostics_table}
\end{{table}}

诊断结果显示，depends\_on、risk\_level 和 safety\_gate 在五个模型中逐步完全一致，因此对应指标在主结果表中完全重复是预期现象。equipment 也有较高的一致比例。真正能反映模型差异的主要是 action\_type、step\_type，以及成本和延迟。后续 V0.2 应把报告表格拆分为“模型判别指标”和“pipeline 控制指标”，并补充 macro-F1、非 other 子集准确率、per-class recall 和 safety recall。

从实际应用角度看，APAG 可以作为未来具身科研机器人系统的协议理解层和安全审计层，但它不能直接替代设备级 planner 或人工审批。当前输出适合做离线分析、静态检查和 benchmark 评价，不适合直接进入真实实验执行。

更进一步说，V0.1 的结果提示了一条务实路线：不要把大语言模型一次性推到实验执行端，而应先让模型在受控 schema 内完成可检查的中间表示，再由规则、校验器和人在回路机制逐步提高可靠性。即使模型分类准确率并不高，当前闭环仍然有价值，因为它暴露了错误集中出现的位置，并提供了可复现实验框架。对于安全敏感的科研自动化任务，能够稳定发现问题本身就是方法建设的一部分。

\section{{研究总结（Conclusions）}}

\subsection{{主要工作总结（Conclusions）}}

SafeProtoBench V0.1 已经形成一个可复现的 448 条最终数据库，覆盖 {total_steps} 个 APAG 步骤，并具有明确的低风险筛选、安全标签、schema、词表和 frozen 版本。Ultra-fast step-classification baseline 能够稳定产出可评价的 APAG-like prediction，五个模型均完成 448/448 覆盖和 1.0 parse success。模型间差异主要体现在 action\_type、step\_type、token 成本和延迟上，而不是结构合法性。

\subsection{{研究局限性（Limitations）}}

本报告的主要局限有四点。第一，448 条 gold APAG 是 rule-assisted gold，仍需专家抽检和人工精修测试集。第二，V0.1 数据库规模小于原始研究方案中的 600--1000 条目标。第三，当前 baseline 不是完整 APAG 端到端生成，模型能力评价集中在 step\_type 和 action\_type。第四，equipment、dependency、risk 和 safety 很大程度由本地规则补全，相关指标需要谨慎解释。

这些局限也决定了本报告的使用边界：它适合作为 V0.1 阶段的工程闭环、实验记录和后续论文实验设计依据，但还不应被包装成完整 benchmark 论文的最终证据。尤其是人工评估和安全门控召回尚未充分展开，意味着报告中的安全相关结论主要说明当前 pipeline 的保守行为，而不是证明模型已经具备可靠风险识别能力。

\subsection{{未来改进方向（Future Works）}}

下一步建议按研究方案推进 V0.2：扩展到 600--1000 条样本；抽取 100--200 条高质量人工复核测试集；实现完整 APAG direct generation、schema-constrained generation、RAG-enhanced translation 和 rule repair baseline；单独构建 safety gate stress set；补充复杂度分组分析和真正多方法消融实验；最后把 APAG、validator、评价脚本和安全过滤说明整理为论文附录与可复现代码包。

\section{{参考文献（References）}}

\begin{{enumerate}}
\item protocols.io. Public protocol sharing platform and protocol metadata source.
\item OpenAI. Model prompting and structured output documentation.
\item Google DeepMind. Gemini model family documentation.
\item DeepSeek. DeepSeek model documentation and API records.
\item Moonshot AI. Moonshot model API records.
\item Alibaba Cloud DashScope. Qwen model API records.
\item Opentrons. Open-source laboratory automation protocol examples.
\item Autoprotocol. Standardized laboratory protocol representation.
\item LabOP/PAML. Laboratory protocol modeling references.
\item SafeProtoBench project files: APAG schema, action vocabulary, equipment vocabulary, risk taxonomy, evaluator scripts and frozen dataset manifest.
\end{{enumerate}}

\appendix
\section{{项目文件索引}}

为避免报告只呈现实验结果而忽略工程资产，本节对项目中可公开提及、且与 V0.1 闭环直接相关的文件进行归类说明。未列入报告的文件主要包括 \texttt{{.env}}、虚拟环境、系统缓存、\texttt{{.DS\_Store}}、LaTeX 辅助文件和临时渲染 PNG 等，它们不属于研究交付物，也不适合写入正式报告。

\footnotesize
\begin{{longtable}}{{>{{\raggedright\arraybackslash}}p{{0.20\linewidth}}>{{\raggedright\arraybackslash}}p{{0.72\linewidth}}}}
\caption{{SafeProtoBench V0.1 主要项目文件索引。}}\\
\toprule
类别 & 文件与用途 \\
\midrule
\endfirsthead
\toprule
类别 & 文件与用途 \\
\midrule
\endhead
数据采集与筛选代码 & \texttt{{src/fetch\_protocols\_io\_candidates.py}}、\texttt{{src/fetch\_osf\_candidates.py}}、\texttt{{src/merge\_source\_candidates.py}}、\texttt{{src/screen\_protocols\_io\_candidates.py}}、\texttt{{src/promote\_review\_sources.py}}、\texttt{{src/fetch\_review\_protocol\_full\_text.py}}、\texttt{{src/review\_and\_clean.py}}。这些脚本对应公开协议抓取、来源合并、安全初筛、全文抓取和 cleaned protocol 生成。 \\
APAG 构建与校验代码 & \texttt{{src/generate\_real\_apag\_draft.py}}、\texttt{{src/validator\_draft\_apag.py}}、\texttt{{src/promote\_reviewed\_apag\_to\_gold.py}}、\texttt{{src/promote\_confirmed\_real\_protocols.py}}、\texttt{{src/promote\_all\_queue\_to\_gold.py}}。这些脚本对应 APAG draft、review queue、validator 和 gold promotion。 \\
模型 baseline 代码 & \texttt{{src/baseline\_direct\_glm.py}}、\texttt{{src/baseline\_direct\_gemini.py}}、\texttt{{src/baseline\_direct\_deepseek.py}}、\texttt{{src/baseline\_direct\_kimi.py}}、\texttt{{src/baseline\_direct\_qwen.py}}、\texttt{{src/baseline\_direct\_openai.py}}。当前报告实际使用 GLM、Gemini、DeepSeek、Kimi、Qwen 五个输出文件，OpenAI 脚本作为同类接口预留。 \\
评价与报告脚本 & \texttt{{src/evaluator.py}} 以及 \texttt{{scripts/check\_baseline\_outputs.py}}、\texttt{{scripts/evaluate\_model\_outputs.py}}、\texttt{{scripts/summarize\_eval\_results.py}}、\texttt{{scripts/analyze\_error\_cases.py}}、\texttt{{scripts/run\_ablation\_from\_existing\_outputs.py}}、\texttt{{scripts/generate\_chinese\_experiment\_report.py}}、\texttt{{scripts/generate\_latex\_experiment\_report.py}}、\texttt{{scripts/safeprotobench\_eval\_utils.py}}。 \\
Schema、词表和提示词 & \texttt{{schemas/apag\_schema\_v0.1.json}}、\texttt{{vocab/action\_vocab\_v0.1.json}}、\texttt{{vocab/equipment\_vocab\_v0.1.json}}、\texttt{{vocab/risk\_taxonomy\_v0.1.json}}、\texttt{{vocab/source\_screening\_keywords\_v0.1.json}}、\texttt{{prompts/direct\_prompt\_v0.1.txt}}。 \\
文档与规范 & \texttt{{docs/annotation\_guideline\_v0.1.md}}、\texttt{{docs/safety\_policy\_v0.1.md}}、\texttt{{docs/mvp\_v0.1\_record.md}}、\texttt{{SafeProtoBench\_后续实验与中文报告\_Codex执行说明.md}} 和研究方案、实验报告模板。 \\
原始与中间数据 & \texttt{{data/raw/}} 下保存 source candidates、screened candidates、LLM review、rejected protocols 和 full text；\texttt{{data/processed/}} 下保存 real protocols 与 draft；\texttt{{data/annotations/}} 下保存 APAG draft、review queue、draft errors 和 gold。 \\
Frozen 数据集 & \texttt{{data/frozen/safeprotobench\_real\_apag\_400\_v0.1/}} 下保存 \texttt{{real\_apag\_gold\_v0.1.jsonl}}、\texttt{{manifest.json}}、\texttt{{schemas/apag\_schema\_v0.1.json}}，以及 \texttt{{vocab/action\_vocab\_v0.1.json}}、\texttt{{vocab/equipment\_vocab\_v0.1.json}}、\texttt{{vocab/risk\_taxonomy\_v0.1.json}}，是本报告 448 条最终数据库的直接来源。 \\
模型输出与评价结果 & \texttt{{results/model\_outputs/}} 下保存五模型输出；\texttt{{results/eval/}} 下保存五个模型评价 JSON；\texttt{{results/tables/}} 下保存主结果、token/延迟、错误类型、消融、完整性检查和字段诊断表。 \\
图表与报告 & \texttt{{results/figures/}} 下保存全部可视化图；\texttt{{reports/}} 下保存 Markdown、LaTeX 和 PDF 报告。 \\
\bottomrule
\end{{longtable}}
\normalsize

这份索引也说明：当前报告此前已经覆盖项目主线文件，但没有逐项列出所有可提及工程资产。补充该表后，读者可以从报告直接定位数据来源、构建脚本、baseline 脚本、评价结果和图表。

\section{{最终交付对照与复现说明}}

研究方案第 8.2 节要求最终交付包括“数据和代码”“实验结果与分析”和“实验报告”三类内容。按 V0.1 当前 448 条 frozen 数据库口径检查，本项目已经形成可运行工程闭环，但仍未达到研究方案中面向完整论文投稿的全部理想目标。表 \ref{{tab:deliverable-audit}} 给出交付物对照。

\begin{{longtable}}{{p{{0.20\linewidth}}p{{0.45\linewidth}}p{{0.24\linewidth}}}}
\caption{{研究方案最终交付要求与 V0.1 当前交付状态对照。}}
\label{{tab:deliverable-audit}}\\
\toprule
交付类别 & 当前已有内容 & 状态 \\
\midrule
\endfirsthead
\toprule
交付类别 & 当前已有内容 & 状态 \\
\midrule
\endhead
数据清洗代码 & \texttt{{src/}} 下包含采集、来源合并、安全筛选、清洗、review queue 和 gold promotion 脚本。 & 已覆盖 V0.1 \\
数据构造说明文档 & \texttt{{docs/}} 中包含标注规范、安全策略和 MVP 记录；frozen 数据集中包含版本 manifest。 & 基本覆盖，仍可扩写为独立数据说明书 \\
Schema 与词表 & \texttt{{schemas/}} 与 \texttt{{vocab/}} 保留 APAG schema、动作词表、设备词表、风险体系和筛选关键词；frozen 目录中保留同版副本。 & 已覆盖 \\
训练和测试代码 & 本阶段没有训练模型；已有五模型 baseline 调用、完整性检查、评价、汇总、错误分析和消融脚本。 & V0.1 适用，但不是完整训练/测试框架 \\
模型配置文件与提示词 & \texttt{{prompts/}} 保留 direct prompt，各模型 baseline 脚本记录调用逻辑；API key 与私有环境配置不进入报告。 & 部分覆盖 \\
实验结果表 & \texttt{{results/tables/}} 中保存主结果、token/延迟、错误类型、完整性检查、消融和字段诊断表。 & 已覆盖 \\
消融实验结果 & \texttt{{results/tables/}} 和 \texttt{{results/figures/}} 中已生成消融表与图；当前为基于现有预测的反事实消融。 & 部分覆盖 \\
实验图表 & \texttt{{results/figures/}} 下已生成数据分布、主结果、token/延迟、消融、错误类型和框架图。 & 已覆盖 \\
案例与失败案例分析 & \texttt{{results/tables/}} 中保存 top error examples；报告错误分析章节覆盖主要失败类型。 & 已覆盖，后续可补人工案例详解 \\
完整实验报告 & 已生成 Markdown、LaTeX 和 PDF 三种版本，并按实验报告模板重排章节。 & 已覆盖 \\
\bottomrule
\end{{longtable}}

若按最初研究方案中的完整论文级目标检查，V0.1 仍有以下缺口：第一，样本规模为 448 条，尚未扩展到 600--1000 条；第二，尚未形成 200--300 条人工精修测试集和正式 train/dev/test 划分；第三，当前 baseline 不是完整 APAG direct generation、schema-constrained generation、RAG-enhanced translation 或 rule-validated repair；第四，当前消融是反事实消融，不是重跑完整方法模块后的消融；第五，缺少人工评估、复杂度分组实验、safety gate stress set、macro-F1/per-class recall/非 other 子集指标和论文级 20 篇以上参考文献。上述缺口不影响 V0.1 作为闭环原型报告成立，但应作为 V0.2 和论文投稿前的补充重点。

\subsection{{复现实验命令}}

\begin{{verbatim}}
python scripts/check_baseline_outputs.py
python scripts/evaluate_model_outputs.py
python scripts/summarize_eval_results.py
python scripts/analyze_error_cases.py
python scripts/generate_latex_experiment_report.py
xelatex reports/SafeProtoBench_中文实验报告_v0.1.tex
\end{{verbatim}}

\end{{document}}
"""


def build_markdown(gold, comparison, token, errors, ablation, diagnostics):
    record_count = len(gold)
    total_steps = sum(len(record.get("steps", [])) for record in gold)
    step_counts = [len(record.get("steps", [])) for record in gold]
    domain_counter = Counter(record.get("domain", "unknown") for record in gold)
    top_errors = errors.groupby("error_type")["count"].sum().sort_values(ascending=False).head(8)

    comparison_md = comparison[
        [
            "model_name",
            "coverage_rate",
            "json_parse_success_rate",
            "action_type_accuracy",
            "step_type_accuracy",
            "equipment_jaccard",
            "risk_level_accuracy",
            "safety_gate_accuracy",
        ]
    ].to_markdown(index=False, floatfmt=".3f")
    token_md = token[
        [
            "model_name",
            "records",
            "token_source",
            "total_tokens",
            "avg_total_tokens_per_record",
            "total_elapsed_seconds",
            "avg_elapsed_seconds",
        ]
    ].to_markdown(index=False, floatfmt=".3f")
    errors_md = top_errors.reset_index().to_markdown(index=False)
    ablation_md = ablation[
        [
            "variant",
            "action_type_accuracy",
            "step_type_accuracy",
            "equipment_jaccard",
            "dependency_exact_match_rate",
            "risk_level_accuracy",
            "safety_gate_accuracy",
        ]
    ].to_markdown(index=False, floatfmt=".3f")
    diagnostics_md = diagnostics.to_markdown(index=False, floatfmt=".3f")

    return f"""# SafeProtoBench：面向具身科研机器人的安全可审计实验协议结构化与动作计划转换基准实验报告（V0.1）

作者：沈扬

> 本版报告将 frozen 的 448 条 APAG gold 样本作为 V0.1 最终数据库。完整排版版见同目录下的 LaTeX/PDF 文件。

## 摘要

SafeProtoBench V0.1 面向 Safe Protocol-to-Plan Translation 任务：在严格低风险边界内，将公开自然语言科研协议转换为结构化、可审计、可校验的 Abstract Protocol Action Graph（APAG）。当前最终数据库包含 {record_count} 条 APAG gold、{total_steps} 个步骤，平均 {sum(step_counts)/len(step_counts):.2f} 步/条，覆盖领域为 {dict(domain_counter)}。

本实验评测 GLM、Gemini、DeepSeek、Kimi 和 Qwen 五类 ultra-fast step-classification baseline。模型只预测 `step_type` 与 `action_type`，本地规则补全 `equipment`、`depends_on`、`risk_level`、`safety_gate` 和 APAG-like structure。因此本报告不声称模型已经完成完整 APAG 端到端生成，也不声称输出可直接执行真实实验。

## 1 引言（Introduction）

### 1.1 研究背景（Background）

本实验的核心任务是 Safe Protocol-to-Plan Translation：把公开低风险科研协议转换为 APAG 安全中间表示，而不是直接生成机器人控制代码。与协议问答、步骤排序或普通摘要不同，本任务同时关注结构合法性、动作抽象、设备映射、依赖关系、安全门控和可复现评价。

APAG 所处的位置介于自然语言协议和设备级执行系统之间。自然语言协议保留研究人员意图，但表达松散；设备级执行代码要求明确参数、接口和异常处理，安全责任很高。APAG 将二者隔开，只描述抽象步骤、动作类型、设备类别、依赖关系和安全门控，使模型输出先接受结构检查、词表检查和风险审查，而不是直接进入真实实验执行。

### 1.2 现有方法的不足（Research Status）

现有协议共享平台主要面向人类读者，自动化协议语言通常假设协议已经结构化，LLM 协议 benchmark 多关注问答、排序、纠错或摘要，较少同时覆盖动作图、设备映射、依赖建模、安全门控和可审计 schema。

现有方法的不足不只是精度问题，还包括评价对象不完整和安全边界不清晰。只评价文本问答，无法保证完整步骤图可校验；只评价 JSON 合法性，可能得到结构正确但语义错误的计划；直接评价机器人代码，又会过早进入高风险执行层。因此 V0.1 先把问题收束到可复现、可审计的结构化中间表示上。

### 1.3 研究核心思路与贡献（Contributions）

本阶段的贡献是完成 V0.1 闭环：公开协议筛选、APAG schema/vocab/risk taxonomy、rule-assisted gold、frozen 数据库、五模型 baseline、评价器、错误分析、消融诊断和 PDF 报告。它是 closed-loop benchmark prototype，不是最终 AAAI 级完整 benchmark。

## 2 相关工作（Related Works）

本实验与协议数据库、自动化协议语言和协议理解 benchmark 均相关，但重点不在直接执行机器人代码，而在 APAG 安全中间表示、统一 schema、规则校验和可复现评价闭环。

与传统 benchmark 相比，本工作更接近“数据工程 + 表示设计 + 评价框架”的组合型研究。它不是单独证明某个模型最好，而是建立一个可以持续迭代的实验台：未来加入更强模型、RAG、schema-constrained decoding 或 rule repair 方法时，可以沿用同一 frozen 数据、schema 和 evaluator 进行横向比较。

## 3 方法（Methods）

### 3.1 任务定义与符号约定（Task Definition & Notations）

输入为自然语言协议步骤序列，输出为 APAG 结构化动作图。V0.1 baseline 中模型主要预测 `step_type` 和 `action_type`，其他字段由本地规则补全。

一个预测结果只有“看起来像 APAG”是不够的。它需要同时满足结构可解析、语义映射合理、安全边界清楚三类条件。V0.1 由于只让模型预测两个分类字段，因此不能完整检验端到端 APAG 生成能力，但可以检验模型是否至少具备稳定的步骤语义识别基础。

### 3.2 模型 / 系统总体框架（Framework）

![系统框架](../results/figures/safeprotobench_framework_v0.1.png)

整体流程遵循“先过滤再建模、先校验再解释”的原则。安全筛选放在模型调用之前，避免明显不适合自动化处理的协议进入后续流程；模型输出进入结论之前，必须经过解析、字段检查、词表检查和 gold 对齐。

V0.1 不是直接从原始协议跳到最终 448 条 gold。项目早期先完成任务边界、安全边界、APAG schema、动作词表、设备词表、风险分类、标注规范、JSON schema 校验器、基础评价脚本和 LLM baseline 的最小闭环；随后接入 protocols.io 公开协议来源，通过关键词初筛和 LLM include/exclude 判断形成 cleaned protocol draft；再把真实协议推进到 APAG draft、validator、review queue、gold promotion 和 frozen 数据集。

### 3.3 关键模块设计（Key Components）

关键模块包括低风险筛选、APAG schema、受控词表、risk taxonomy、规则辅助 gold 生成、validator、五模型 step classifier 和自动 evaluator。

五模型 baseline 使用相同任务定义和输出约束，使结果差异主要来自模型对步骤文本的分类判断，而不是提示格式或后处理差异。评价器以 protocol_id 为对齐单元，以步骤为主要统计单元，因此能够同时给出协议层覆盖率和步骤层错误分布。

APAG schema 在项目推进中从极简实验格式升级为 benchmark 格式，加入 protocol/source/annotation 信息、graph_summary、结构化 inputs/outputs、parameters、risk_level、safety_gate 和 uncertainty 字段。validator 也不只是 pass/fail 检查器，还承担 review queue 生成和 gold promotion 前的质量闸门作用，检查 schema 合法性、步骤顺序、依赖关系、step_count 一致性和 safety gate 一致性。

## 4 实验（Experiments）

### 4.1 数据集（Datasets）

448 条样本在本报告中作为 V0.1 最终数据库，含义是本轮实验分母固定、结果固定、版本冻结；不是说数据规模已经达到最初研究方案中的 600-1000 条目标。当前数据库质量控制来自来源追踪、低风险筛选、schema 校验、词表约束和 frozen 版本管理。局限是 gold 仍带有 rule-assisted 成分，后续需要人工复核测试集。

这个“最终数据库”的口径主要是为了保证本轮报告的所有表格、图和错误统计互相对应，避免在写作过程中继续增删样本造成指标漂移。对于 V0.1 这种以闭环验证为主的阶段，稳定分母比追求更大但未充分校验的数据量更重要。

数据构建过程经过多轮筛选和扩展。早期 protocols.io 候选规模约为 1000 条，最终可用样本很少；随后扩大候选抓取到约 5000 条，并把搜索关键词从过细短语调整为 observation、measurement、calibration、monitoring、survey、sensor、camera、LiDAR、ImageJ、water quality、soil、weather、biodiversity 等更宽泛的低风险方向。扩展后经规则筛选形成 142 条候选，再经 LLM review and clean 得到 39 条 real protocol draft。后续继续批量生成 APAG draft、运行 validator、进行快速确认与 gold promotion，最终形成当前 448 条 frozen APAG gold。

筛选过程中也暴露出三类需要控制的风险：重复或近重复协议会降低 benchmark 信息增量；显微镜校准、ImageJ 测量或传感器流程等边界型低风险协议需要避免扩展到湿实验或样本制备；LLM review 可能误收或误杀，需要通过 rejected 样本抽查持续校准 include/exclude 标准。

![领域分布](../results/figures/dataset_domain_distribution_v0.1.png)

![步骤数分布](../results/figures/dataset_step_count_distribution_v0.1.png)

![动作和设备分布](../results/figures/gold_action_type_top12_v0.1.png)

![安全门控分布](../results/figures/gold_safety_gate_distribution_v0.1.png)

### 4.2 评估指标（Metrics）

指标包括 coverage、parse success、字段完整性、action/step type accuracy、equipment Jaccard、dependency exact match、risk/safety accuracy、token 成本和延迟。当前主表使用 micro accuracy，后续应补充 macro-F1、per-class recall、非 `other` 子集准确率和 safety recall。

本报告对指标采取保守解释：coverage、parse success 和字段完整性主要说明工程流程是否稳定；`action_type` 与 `step_type` 更接近模型语义理解能力；`equipment`、`dependency`、`risk` 和 `safety` 在当前 baseline 下受到本地规则强影响，只能作为 pipeline 行为参考。

### 4.3 基线方法（Baselines）

五个模型均采用 ultra-fast step-classification baseline：模型只预测 `step_type` 与 `action_type`，本地规则补全其他 APAG 字段。

选择这一 baseline 是工程折中。完整 APAG generation 更接近最终目标，但早期容易受到 JSON 解析失败、字段遗漏、词表漂移和模型自由发挥影响。step-classification baseline 先把问题压缩到步骤语义分类上，获得稳定、可比较、可解释的基础读数。

### 4.4 实现细节（Implementation Details） / 实验设置（Settings）

实验使用 frozen gold 和现有五模型输出，不重新采集数据、不重新调用模型。GLM token 使用输出字符估计，其余模型使用 API usage。

因此，报告中的所有结果完全对应当前文件夹中的既有输出。模型 API 的网络波动、供应商侧版本变化和计费策略变化不进入能力指标解释，GLM token 估计也仅用于成本量级对比。

在全量 baseline 之前，项目采用先小规模 smoke test、再扩展全量评测的策略：先用少量样本检查 JSON 合法性、schema 合法性、vocab 合法性和 evaluator 可读性，再运行 448 条全量输出。baseline、validator 和 evaluator 共享 action vocab、equipment vocab 与 risk taxonomy，减少模型自由生成造成的字段漂移。API 调用层面也需要保存 raw response、记录 error log，并支持 limit/resume，以降低中途失败后的重复调用成本。

### 4.5 实验主结果（Main Results）

{comparison_md}

![核心指标](../results/figures/model_core_metrics_v0.1.png)

从结果读法看，主表不应被理解为“模型已经很好地完成 APAG 转换”。五个模型的结构指标稳定，说明 pipeline 能稳定地产生可评价对象；但 `action_type` 与 `step_type` 准确率仍然较低，说明自然语言步骤到受控动作词表的映射仍有明显难度。设备 Jaccard 偏低也提示简单关键词规则难以覆盖真实协议中设备、软件、记录介质和上下文实体之间的差异。

### 为什么表格数值高度相似

这些重复值主要来自 pipeline 设计：五个模型只预测 `step_type` 和 `action_type`，`depends_on`、`risk_level`、`safety_gate` 以及大量 `equipment` 由同一套本地规则补全。因此这些指标更适合作为 pipeline 稳定性指标，而不是模型区分指标。

{diagnostics_md}

真正适合比较模型差异的是 `action_type_accuracy`、`step_type_accuracy`、token 成本和延迟。后续应补充 macro-F1、非 `other` 子集准确率、per-class recall 和 safety recall。

当前主表使用 micro accuracy，因此会受 `other` 类别占比影响。消融结果显示 majority default=`other` 在 micro accuracy 上甚至可能高于完整模型输出，这说明后续不能只看一个总体准确率，而应拆分模型判别指标和 pipeline 控制指标。

这一点对后续实验设计很关键。如果只看总体准确率，模型可能通过保守预测多数类取得看似不错的分数，却无法在真正有意义的少数类动作上提供区分能力。V0.2 应采用“总体指标 + 非 other 子集指标 + macro 指标”的组合，并把高频类与长尾类分开分析。

### Token 与延迟

{token_md}

GLM 的 token usage 在原输出中缺失；表中 GLM token 使用 `raw_response` 输出字符数 / 4 估计 completion tokens，并用其他四个模型的平均 prompt tokens/record 估计 prompt tokens，已在 `token_source` 标出。

![Token 成本](../results/figures/token_cost_by_model_v0.1.png)

![延迟](../results/figures/latency_by_model_v0.1.png)

### 4.6 消融实验（Ablation Study）

{ablation_md}

![消融图](../results/figures/ablation_counterfactual_metrics_v0.1.png)

### 4.7 案例分析 / 错误分析（Case Study / Error Study）

{errors_md}

![错误类型堆叠图](../results/figures/error_type_stacked_by_model_v0.1.png)

失败机制大致可分为三类：第一类是词义近邻错误，例如 `observe`、`measure` 和 `record` 容易互相混淆；第二类是上下文角色错误，同一个动作词在不同协议阶段可能表示准备、质检或人工确认；第三类是表示粒度错误，gold 使用抽象设备类别，而协议文本可能出现具体品牌、软件、表格或移动设备名称。后续方法需要结合步骤上下文、依赖关系和词表检索，而不能只依赖单步分类。

### 4.8 可视化分析（Visualizations）

上文已插入领域分布、步骤数分布、核心指标、token/延迟、消融和错误类型图。

### 4.9 稳健性、公平性与泛化分析（Robustness, Fairness & Generalization）

五模型均完成 448/448 覆盖，说明当前 pipeline 工程稳定；但领域分布偏向 sensor/imaging 与 safe data analysis，不能声称对全部科研协议泛化。

这里的稳健性更多是“系统运行稳健”，还不是“模型语义稳健”。脚本、解析和评价链条能够稳定处理所有样本，但模型是否能在不同领域、不同步骤长度和不同设备密度下保持相同性能，还需要后续分组实验支持。

## 5 讨论（Discussion）

主要错误来自设备漏检、步骤类型混淆、动作类型混淆和设备幻觉。动作层面常见 `capture`/`record`、`observe`/`measure`、`prepare`/`setup`/`configure` 混淆；设备层面主要受本地关键词规则影响；安全门控错误数量不大但优先级高，后续应单独构建 safety gate stress set。消融还显示 majority default=`other` 在 micro accuracy 上偏高，后续应增加 macro-F1、per-class recall 和非 `other` 子集指标。

更重要的是，V0.1 说明了一条务实路线：不要把大语言模型一次性推到实验执行端，而应先让模型在受控 schema 内完成可检查的中间表示，再由规则、校验器和人在回路机制逐步提高可靠性。即使模型分类准确率并不高，当前闭环仍然有价值，因为它暴露了错误集中出现的位置，并提供了可复现实验框架。

## 6 研究总结（Conclusions）

### 6.1 主要工作总结（Conclusions）

V0.1 已完成从公开协议、低风险筛选、APAG schema/vocab/risk taxonomy、rule-assisted gold、frozen 数据集、五模型 baseline、自动评价、错误分析到 LaTeX/PDF 报告的完整闭环。下一步应扩展数据库、建设人工复核测试集，并实现完整 APAG direct generation、schema-constrained generation、RAG 和 rule repair baseline。

### 6.2 研究局限性（Limitations）

当前 gold 仍为 rule-assisted gold，数据规模为 448 条，baseline 不是完整 APAG 端到端生成，equipment/dependency/risk/safety 很大程度来自本地规则补全。

这些局限决定了本报告的使用边界：它适合作为 V0.1 阶段的工程闭环、实验记录和后续论文实验设计依据，但还不应被包装成完整 benchmark 论文的最终证据。尤其是人工评估和安全门控召回尚未充分展开，报告中的安全相关结论主要说明当前 pipeline 的保守行为，而不是证明模型已经具备可靠风险识别能力。

### 6.3 未来改进方向（Future Works）

后续应扩展到 600-1000 条样本，抽取人工复核测试集，补充完整 APAG generation、schema-constrained generation、RAG、rule repair、安全门控压力测试和更细粒度指标。

## 7 参考文献（References）

见 PDF 版参考文献。

## 8 附录（Appendix）

### 8.1 项目文件索引

为了检查报告是否覆盖项目中可公开提及的工程资产，本节按功能列出主要文件。未列入正式报告的内容包括 `.env`、虚拟环境、系统缓存、`.DS_Store`、LaTeX 辅助文件和临时渲染图，它们不属于研究交付物。

| 类别 | 可提及文件 |
|:--|:--|
| 数据采集与筛选代码 | `src/fetch_protocols_io_candidates.py`、`src/fetch_osf_candidates.py`、`src/merge_source_candidates.py`、`src/screen_protocols_io_candidates.py`、`src/promote_review_sources.py`、`src/fetch_review_protocol_full_text.py`、`src/review_and_clean.py` |
| APAG 构建与校验代码 | `src/generate_real_apag_draft.py`、`src/validator_draft_apag.py`、`src/promote_reviewed_apag_to_gold.py`、`src/promote_confirmed_real_protocols.py`、`src/promote_all_queue_to_gold.py` |
| 模型 baseline 代码 | `src/baseline_direct_glm.py`、`src/baseline_direct_gemini.py`、`src/baseline_direct_deepseek.py`、`src/baseline_direct_kimi.py`、`src/baseline_direct_qwen.py`、`src/baseline_direct_openai.py` |
| 评价与报告脚本 | `src/evaluator.py`、`scripts/check_baseline_outputs.py`、`scripts/evaluate_model_outputs.py`、`scripts/summarize_eval_results.py`、`scripts/analyze_error_cases.py`、`scripts/run_ablation_from_existing_outputs.py`、`scripts/generate_chinese_experiment_report.py`、`scripts/generate_latex_experiment_report.py`、`scripts/safeprotobench_eval_utils.py` |
| Schema、词表和提示词 | `schemas/apag_schema_v0.1.json`、`vocab/action_vocab_v0.1.json`、`vocab/equipment_vocab_v0.1.json`、`vocab/risk_taxonomy_v0.1.json`、`vocab/source_screening_keywords_v0.1.json`、`prompts/direct_prompt_v0.1.txt` |
| 文档与规范 | `docs/annotation_guideline_v0.1.md`、`docs/safety_policy_v0.1.md`、`docs/mvp_v0.1_record.md`、`SafeProtoBench_后续实验与中文报告_Codex执行说明.md`、研究方案和实验报告模板 |
| 原始与中间数据 | `data/raw/*.jsonl`、`data/processed/*.jsonl`、`data/processed/rule_clean_cache_v0.1.sqlite`、`data/annotations/*.jsonl` |
| Frozen 数据集 | `data/frozen/safeprotobench_real_apag_400_v0.1/real_apag_gold_v0.1.jsonl`、`data/frozen/safeprotobench_real_apag_400_v0.1/manifest.json`、`data/frozen/safeprotobench_real_apag_400_v0.1/schemas/apag_schema_v0.1.json`、`data/frozen/safeprotobench_real_apag_400_v0.1/vocab/action_vocab_v0.1.json`、`data/frozen/safeprotobench_real_apag_400_v0.1/vocab/equipment_vocab_v0.1.json`、`data/frozen/safeprotobench_real_apag_400_v0.1/vocab/risk_taxonomy_v0.1.json` |
| 模型输出与评价结果 | `results/model_outputs/*.jsonl`、`results/eval/*.json`、`results/tables/*.csv`、`results/tables/error_cases_top_examples_v0.1.jsonl` |
| 图表与报告 | `results/figures/*.png`、`reports/SafeProtoBench_中文实验报告_v0.1.md`、`.tex`、`.pdf` |
对照当前报告，原先已经覆盖了项目主线文件，但没有逐项列出所有可提及工程资产，尤其是 baseline 脚本、frozen 文件、五模型输出、评价 JSON 和部分结果表。加入本节后，报告能更完整地指向整个工程目录。

### 8.2 最终交付对照

按照研究方案第 8.2 节，最终交付应包括“数据和代码”“实验结果与分析”和“实验报告”三类。按 V0.1 当前 448 条 frozen 数据库口径检查，本项目已经形成可运行闭环，但还没有达到完整论文投稿版本的全部理想目标。

| 交付类别 | 当前已有内容 | 状态 |
|:--|:--|:--|
| 数据清洗代码 | `src/fetch_protocols_io_candidates.py`、`src/fetch_osf_candidates.py`、`src/screen_protocols_io_candidates.py`、`src/review_and_clean.py` 等 | 已覆盖 V0.1 |
| 数据构造说明文档 | `docs/annotation_guideline_v0.1.md`、`docs/safety_policy_v0.1.md`、`docs/mvp_v0.1_record.md`、frozen `manifest.json` | 基本覆盖，仍可扩写 |
| Schema 与词表 | `schemas/apag_schema_v0.1.json`、`vocab/action_vocab_v0.1.json`、`vocab/equipment_vocab_v0.1.json`、`vocab/risk_taxonomy_v0.1.json` | 已覆盖 |
| 训练和测试代码 | 本阶段没有训练模型；已有五模型 baseline、完整性检查、评价器、汇总、错误分析和消融脚本 | V0.1 适用，但不是完整训练/测试框架 |
| 模型配置文件与提示词 | `prompts/direct_prompt_v0.1.txt` 和各模型 baseline 脚本记录调用逻辑 | 部分覆盖 |
| 实验结果表 | `results/tables/model_comparison_v0.1.csv`、`token_latency_summary_v0.1.csv`、`error_type_summary_v0.1.csv`、`baseline_output_integrity_v0.1.csv` 等 | 已覆盖 |
| 消融实验结果 | `ablation_summary_v0.1.csv` 与消融图已生成 | 部分覆盖；当前是反事实消融，不是真实多方法重跑 |
| 实验图表 | `results/figures` 下的数据分布、主结果、token/延迟、消融、错误类型和框架图 | 已覆盖 |
| 案例与失败案例分析 | `results/tables/error_cases_top_examples_v0.1.jsonl` 与报告错误分析章节 | 已覆盖，后续可补人工案例详解 |
| 完整实验报告 | Markdown、LaTeX、PDF 三种版本 | 已覆盖 |

### 8.3 相对完整研究方案仍缺的内容

如果按最初研究方案中的完整论文级目标检查，当前 V0.1 还缺：600-1000 条扩展数据集、200-300 条人工精修测试集、正式 train/dev/test 划分、完整 APAG direct generation / schema-constrained / RAG / rule repair / SafeProto-Translator 多方法对比、真实重跑消融、人工评估、复杂度分组实验、safety gate stress set、macro-F1 / per-class recall / 非 `other` 子集指标，以及论文级 20 篇以上参考文献。

因此，本报告目前不缺 V0.1 闭环交付的核心内容；缺的是从 V0.1 原型报告升级到完整论文投稿版所需的扩展实验和补充材料。

### 8.4 复现实验命令

```bash
python scripts/check_baseline_outputs.py
python scripts/evaluate_model_outputs.py
python scripts/summarize_eval_results.py
python scripts/analyze_error_cases.py
python scripts/generate_latex_experiment_report.py
xelatex reports/SafeProtoBench_中文实验报告_v0.1.tex
```
"""


def main():
    ensure_dirs()
    gold = load_jsonl(GOLD_PATH)
    comparison = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "model_comparison_v0.1.csv")
    token = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "token_latency_summary_v0.1.csv")
    errors = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "error_type_summary_v0.1.csv")
    integrity = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "baseline_output_integrity_v0.1.csv")
    ablation = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "ablation_summary_v0.1.csv")
    diagnostics = cross_model_field_diagnostics()
    diagnostics_path = PROJECT_ROOT / "results" / "tables" / "cross_model_field_diagnostics_v0.1.csv"
    diagnostics.to_csv(diagnostics_path, index=False)

    make_figures(gold, comparison, token, errors, ablation)

    tex = build_tex(gold, comparison, token, errors, integrity, ablation, diagnostics)
    tex_path = REPORT_DIR / "SafeProtoBench_中文实验报告_v0.1.tex"
    tex_path.write_text(textwrap.dedent(tex).strip() + "\n", encoding="utf-8")

    md = build_markdown(gold, comparison, token, errors, ablation, diagnostics)
    md_path = REPORT_DIR / "SafeProtoBench_中文实验报告_v0.1.md"
    md_path.write_text(md, encoding="utf-8")

    print(f"Saved: {tex_path}")
    print(f"Saved: {md_path}")
    print(f"Saved: {diagnostics_path}")
    print(f"Saved figures under: {FIG_DIR}")


if __name__ == "__main__":
    main()
