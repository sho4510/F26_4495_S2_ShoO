"""Create comparison tables and research figures from completed offline runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {
    "blender_cpu_samples_per_minute": "Blender CPU (samples/min)",
    "blender_cpu_render_time_seconds": "Blender CPU (legacy seconds)",
    "blender_gpu_samples_per_minute": "Blender GPU (samples/min)",
    "blender_gpu_render_time_seconds": "Blender GPU (legacy seconds)",
    "cpu_passmark_cpuMark": "CPU Mark",
    "cpu_passmark_threadMark": "CPU single-thread",
    "cpu_cinebench_r23_singleScore": "Cinebench R23 single",
    "cpu_cinebench_r23_multiScore": "Cinebench R23 multi",
    "cpu_fiftin_rating": "Historical CPU rating",
    "cpu_openbenchmarking_2021": "OpenBenchmarking (exploratory)",
    "gpu_passmark_G3Dmark": "GPU G3D Mark",
    "gpu_passmark_G2Dmark": "GPU G2D Mark",
    "gpu_geekbench_2022": "GPU Geekbench 2022",
    "gpu_geekbench_2024_unverified_version": "GPU Geekbench 2024*",
    "ram_latency": "RAM latency*",
    "ram_readUncached": "RAM uncached read*",
    "ram_write": "RAM write*",
    "storage_ssd_diskmark": "SSD Disk Mark",
    "storage_hdd_diskmark": "HDD Disk Mark",
}


def table(frame: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    lines = [header, "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                value = f"{value:.2f}" if np.isfinite(value) else "—"
            values.append(str(value).replace("|", " / "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--family", required=True, type=Path)
    args = parser.parse_args()
    primary = pd.read_csv(args.primary / "summary.csv")
    family = pd.read_csv(args.family / "summary.csv")
    test = primary[primary.partition.eq("test")].copy()
    plots = args.primary / "figures"
    plots.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), layout="constrained")
    for ax, components, title in zip(
        axes.flat,
        (("CPU",), ("GPU",), ("RAM",), ("SSD", "HDD")),
        ("CPU", "GPU", "RAM", "Storage"),
        strict=True,
    ):
        subset = test[test.component.isin(components)]
        tasks = sorted(subset.task.unique())
        y = np.arange(len(tasks))
        for offset, model, color, label in (
            (-0.16, "transformer", "#3266a8", "Transformer"),
            (0.16, "catboost", "#df8a38", "CatBoost"),
        ):
            values = subset[subset.model.eq(model)].set_index("task").reindex(tasks)
            ax.barh(y + offset, values.MAPE_mean, height=0.3, color=color, label=label)
            for position, value in zip(y + offset, values.MAPE_mean, strict=True):
                ax.text(
                    value * 1.04, position, f"{value:.1f}%", va="center", fontsize=8
                )
        ax.set_yticks(y, [LABELS.get(t, t) for t in tasks], fontsize=9)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(1, max(100, subset.MAPE_mean.max() * 1.6))
        ax.set_xlabel("Unknown-model test MAPE (%) — log axis")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        ax.legend(fontsize=9)
    fig.suptitle(
        "Same holdouts and features within each task; mean of 3 seeds\nDifferent tasks/populations are NOT a ranking of dataset quality",
        fontsize=14,
    )
    fig.savefig(plots / "unknown_model_comparison.png", dpi=170)
    plt.close(fig)

    names = ["ram_latency", "ram_readUncached", "ram_write", "storage_ssd_diskmark"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    for ax, name in zip(axes.flat, names, strict=True):
        f = pd.read_csv(args.primary / name / "seed_42/test_predictions.csv.gz")
        lower = min(f.target.min(), f.transformer.min())
        upper = max(f.target.max(), f.transformer.max())
        ax.scatter(f.target, f.transformer, s=7, alpha=0.25, color="#3266a8")
        ax.plot([lower, upper], [lower, upper], color="black", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Measured")
        ax.set_ylabel("Transformer predicted")
        ax.set_title(LABELS[name])
        ax.grid(alpha=0.2)
    fig.suptitle("Held-out RAM/SSD models (seed 42); *RAM target units unverified")
    fig.savefig(plots / "ram_ssd_test_predictions.png", dpi=170)
    plt.close(fig)

    combined = test[test.model.eq("transformer")].copy()
    validations = primary[
        primary.model.eq("transformer") & primary.partition.eq("validation")
    ].set_index("task")
    baseline = test[test.model.eq("catboost")].set_index("task")
    combined["validation_MAPE"] = combined.task.map(validations.MAPE_mean)
    combined["CatBoost_test_MAPE"] = combined.task.map(baseline.MAPE_mean)
    combined["Task"] = combined.task.map(LABELS)
    output_cols = [
        "Task",
        "validation_MAPE",
        "MAPE_mean",
        "macro_MAPE_mean",
        "median_APE_mean",
        "p95_APE_mean",
        "CatBoost_test_MAPE",
    ]
    combined[output_cols].to_csv(args.primary / "readable_comparison.csv", index=False)

    fam = family[family.partition.eq("test") & family.model.eq("transformer")].copy()
    fam["Task"] = fam.task.map(LABELS)
    fam_base = family[
        family.partition.eq("test") & family.model.eq("catboost")
    ].set_index("task")
    fam["CatBoost_test_MAPE"] = fam.task.map(fam_base.MAPE_mean)
    counts = pd.read_csv(args.family / "comparison.csv")
    counts = counts[
        counts.partition.eq("test") & counts.model.eq("transformer")
    ].set_index("task")
    fam["test_models"] = fam.task.map(counts.groups)
    fam[
        [
            "Task",
            "test_models",
            "MAPE_mean",
            "macro_MAPE_mean",
            "median_APE_mean",
            "Spearman_mean",
            "CatBoost_test_MAPE",
        ]
    ].to_csv(args.primary / "readable_family_comparison.csv", index=False)

    coverage = []
    detailed = pd.read_csv(args.primary / "comparison.csv")
    test_counts = detailed[
        detailed.model.eq("transformer") & detailed.partition.eq("test")
    ]
    descriptors = json.loads(
        (args.primary / "prepared_tasks/task_descriptors.json").read_text()
    )
    for task in descriptors:
        f = pd.read_csv(args.primary / "prepared_tasks" / f"{task['name']}.csv.gz")
        numerical = f[task["numeric"]]
        evaluated = test_counts[test_counts.task.eq(task["name"])]
        coverage.append(
            {
                "task": task["name"],
                "Task": LABELS[task["name"]],
                "rows_before_evidence_filter": len(f),
                "unique_models_before_evidence_filter": f.group.nunique(),
                "test_models_min": int(evaluated.groups.min()),
                "test_models_max": int(evaluated.groups.max()),
                "test_rows_min": int(evaluated.rows.min()),
                "test_rows_max": int(evaluated.rows.max()),
                "rows_with_any_numeric_evidence": int(
                    numerical.notna().any(axis=1).sum()
                ),
                "numeric_nonmissing_by_column": json.dumps(
                    numerical.notna().sum().to_dict()
                ),
                "notes": " / ".join(task["notes"]),
            }
        )
    pd.DataFrame(coverage).to_csv(args.primary / "feature_coverage.csv", index=False)
    primary_models = list(args.primary.glob("*/seed_*/transformer.pt"))
    family_models = list(args.family.glob("*/seed_*/transformer.pt"))
    audit = pd.read_csv(args.primary / "dataset_audit.csv")
    report = f"""# 部品別Transformerの学習・未知ハードウェア評価

RTX 5090上で実際に学習した。主実験は{len(descriptors)}タスク×3分割で{len(primary_models)}個のTransformer、追加実験は{len(family_models)}個。
既存モデル・データを上書きせず、新しい結果ディレクトリへ保存した。収集システムは復元していない。

## 評価条件

- 未知型番: 同一型番の全scene・全ソフト版・容量違いを同じ分割へまとめる。
- 同じCPU/GPU名は、異なるデータセットでも同じseedの同じ分割になる。
- 各seedで約64% train / 16% validation / 20% test。実数は各split_reportに記録。
- Transformer、CatBoost、context-medianを同じ特徴・同じ分割で比較した。
- checkpointはvalidationだけで選択。testは未知型番として最後に評価した。
- 数値の正規化・欠損補完・category辞書はtrainだけで学習した。
- 製品名、価格、順位、別の性能スコア、性能/価格・性能/電力比は入力に使わない。
- 物理特徴がすべて欠損のGPU等と、trainに一度もないbenchmark contextは除外件数を報告。
- 規格・ソフト・対象hardwareが異なるため、別タスク間のMAPEの大小をデータセット品質の順位と解釈しない。

## 未知型番: 3 seedの平均

以下はTransformerの値。CatBoostは比較用の最終列。低い誤差ほど良い。
MAPEを100から引いてaccuracyと呼ばない。macroは各型番を等しい重みで扱ったMAPE。

{table(combined, output_cols)}

GPU Geekbench 2024*はsnapshot年であり、benchmarkのmajor versionは未確認。2022年表と合算していない。

## 評価できた型番の範囲

各seedで実際にtestへ残った型番数の最小・最大を示す。全型番を評価できたという意味ではない。
特にBlender GPUは物理仕様との照合が限られ、仕様が欠けた型番を除外した結果である。
行数はscene・software・OS違いを含むため、独立したGPU/CPUの台数として数えない。

{table(pd.DataFrame(coverage), ["Task", "test_models_min", "test_models_max", "test_rows_min", "test_rows_max"])}

## 世代・メーカーを丸ごと隠した追加検証

GPUはBlackwell、CPUはIntel Core第12世代、RAMはDDR5、SSDはSamsungをtestへ固定した。
CPUは製品世代、SSDはメーカーholdoutであり、両方を未知architecture評価と呼ばない。
これはseed 42のみの追加実験。validationにもtestの世代・メーカーは含まれない。

{table(fam, ["Task", "test_models", "MAPE_mean", "macro_MAPE_mean", "median_APE_mean", "Spearman_mean", "CatBoost_test_MAPE"])}

DDR5読み出しはMAPE約13%でも順位相関は約-0.045で、型番の優劣を選ぶ能力は確認できない。
Blender GPUの未知型番testはrow MAPE約28%に対し、型番等重みのmacro MAPEは約51%。
Blackwell 12型番の追加結果が良いことを、すべての未知GPUの保証として解釈しない。
CPU Markの第12世代holdoutは約75%の誤差があり、世代をまたぐ予測は不十分。

## RAMモデル

latency、readUncached、writeを別々のTransformerとして学習・保存した。
入力は容量、製品名に明記された一部の転送レート、DDR世代、vendor。
CPU、channel構成、BIOS、完全なtimingがないため、実測集計のばらつきを説明しきれない。
native単位を一次確認できていないため、ns/MB/sと断定せずsource_native_unverifiedで出力する。
DDR5はこの2022年snapshot内で39型番だけである。

## SSDモデル

SSDのDisk Mark専用Transformerを学習した。HDDは別タスク。
同じ名前・容量の重複は中央値にし、名前違いのNVMe prefixをgroupでまとめた。
入力は容量、明記されたPCIe世代・NVMe/SATAヒント、vendor。
NAND/controller/DRAM cache/firmwareがないので、同容量SSDの差を十分に説明できない。
出力はDisk Mark点であり、MB/sやIOPSではない。

## 評価へ投入しなかったデータ

{table(audit[audit.status.isin(["quarantined", "duplicate", "external_validation_only", "insufficient_independent_hardware", "different_workload_and_system_scope"])][["path", "status", "reason"]], ["path", "status", "reason"])}

仕様表はfeature sourceであり、それだけでは性能ターゲットにならない。
SPECworkstationは22システム、SPEC CPUの手元sampleは1システム、MLPerfはmulti-accelerator等の別用途。
これらについて独立CPU/GPUの未知型番精度を捏造していない。
Kaggleの疑わしいscore列を持つ5表と、重複GPU表は学習に使わなかった。

## 結果の使い方

BlenderはBlender用途のモデルとして評価する。Cinebench、PassMark、Geekbenchは別出力。
未知型番testの成功を、将来の未知architectureやPC全体の性能保証へ拡張しない。
OpenBenchmarkingはsuite条件・単位が不完全なので探索用。広いsuite混合から安定した汎用CPU性能を主張しない。
reference catalogは一部未検証であり、仕様の照合・新しいCPU情報の補完が次の改善点。
この実験は予測区間を校正していない。seed間の標準偏差は独立した信頼区間ではない。
selection regretは同じbenchmark条件での性能だけを比較しており、価格や互換性を含むEA評価ではない。

## ファイル

- 全行の比較: comparison.csv / summary.csv / readable_comparison.csv
- データ品質: dataset_audit.csv / feature_coverage.csv
- 学習済みモデル: task/seed_*/transformer.pt、encoder.json、model_info.json
- 学習曲線: task/seed_*/history.csv
- 実測と予測: task/seed_*/test_predictions.csv.gz
- 図: figures/unknown_model_comparison.png、figures/ram_ssd_test_predictions.png
- 追加holdout結果: {args.family.resolve()}
- 推論コマンドと再現方法: Implementation/docs/component_model_training.md
"""
    (args.primary / "REPORT_JP.md").write_text(report, encoding="utf-8")
    manifest = {
        "primary_transformer_models": len(primary_models),
        "family_transformer_models": len(family_models),
        "tasks": len(descriptors),
        "primary_failures": json.loads((args.primary / "failures.json").read_text()),
        "family_failures": json.loads((args.family / "failures.json").read_text()),
        "report": str((args.primary / "REPORT_JP.md").resolve()),
    }
    (args.primary / "experiment_summary.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
