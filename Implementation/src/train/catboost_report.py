"""Display every selected target, earlier dataset comparisons and score definitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Implementation.src.model.catboost_build_evaluator import evaluate_build
from Implementation.src.model.component_scoring import PROFILES
from Implementation.src.process.catboost_datasets import Task
from Implementation.src.train.catboost_train import SELECTION
from Implementation.src.train.training_summary import LABELS, table
from Implementation.src.train.transformer_catboost_comparison import (
    metrics,
    split_task,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--previous",
        type=Path,
        default=Path(
            "Implementation/results/experiments/validation/"
            "component_validation_20261026"
        ),
    )
    args = parser.parse_args()
    output = args.output
    config = json.loads((output / "run_config.json").read_text())
    prepared = Path(config["prepared"])
    seeds = config["seeds"]
    summaries = pd.read_csv(output / "summary.csv")
    tested = summaries[summaries.partition.eq("test")].copy()
    validation = summaries[summaries.partition.eq("validation")].set_index("task")
    tested["validation_MAPE"] = tested.task.map(validation.MAPE)
    tested["target"] = tested.task.map(LABELS)
    tested["display_order"] = tested.task.map(
        {name: index for index, name in enumerate(SELECTION)}
    )
    tested = tested.sort_values("display_order")
    columns = [
        "component",
        "target",
        "validation_MAPE",
        "MAPE",
        "macro_MAPE",
        "p95_APE",
        "Spearman",
        "models_min",
        "models_max",
    ]
    tested[columns].to_csv(output / "results_by_part.csv", index=False)

    prior = pd.read_csv(args.previous / "summary.csv")
    earlier = prior[prior.model.eq("catboost") & prior.partition.eq("test")].copy()
    earlier["target"] = earlier.task.map(LABELS)
    prior_val = prior[
        prior.model.eq("catboost") & prior.partition.eq("validation")
    ].set_index("task")
    prior_transformer = prior[
        prior.model.eq("transformer") & prior.partition.eq("test")
    ].set_index("task")
    earlier["validation_MAPE"] = earlier.task.map(prior_val.MAPE_mean)
    earlier["Transformer_test_MAPE"] = earlier.task.map(prior_transformer.MAPE_mean)
    earlier["selected_for_retraining"] = earlier.task.isin(SELECTION)
    earlier["display_order"] = earlier.component.map(
        {"CPU": 0, "GPU": 1, "RAM": 2, "SSD": 3, "HDD": 4}
    )
    earlier = earlier.sort_values(["display_order", "target"])
    old_columns = [
        "component",
        "target",
        "validation_MAPE",
        "MAPE_mean",
        "macro_MAPE_mean",
        "Transformer_test_MAPE",
        "selected_for_retraining",
    ]
    earlier[old_columns].to_csv(
        output / "all_datasets_previous_comparison.csv", index=False
    )
    hardware_errors = []
    for path in output.glob("*/seed_*/test_predictions.csv.gz"):
        frame = pd.read_csv(path)
        frame["APE"] = abs(frame.catboost - frame.target) / frame.target * 100
        grouped = (
            frame.groupby("group")
            .agg(MAPE=("APE", "mean"), rows=("APE", "size"))
            .reset_index()
        )
        grouped["task"] = path.parent.parent.name
        grouped["seed"] = int(path.parent.name.removeprefix("seed_"))
        hardware_errors.append(grouped)
    hardware_errors = pd.concat(hardware_errors, ignore_index=True)
    hardware_errors.to_csv(output / "test_errors_by_hardware.csv", index=False)
    gpu_outliers = (
        hardware_errors[hardware_errors.task.eq("blender_gpu_samples_per_minute")]
        .sort_values("MAPE", ascending=False)
        .head(5)
    )

    descriptors = {
        d["name"]: d
        for d in json.loads((prepared / "task_descriptors.json").read_text())
    }
    subgroup_scores = []
    for name, subgroup in [
        ("gpu_geekbench_2022", "context"),
        ("ram_latency", "generation"),
        ("ram_readUncached", "generation"),
        ("ram_write", "generation"),
    ]:
        desc = descriptors[name]
        task = Task(
            **{**desc, "frame": pd.read_csv(prepared / f"{name}.csv.gz")}
        ).clean()
        for seed in seeds:
            splits, _ = split_task(task, seed)
            actual = splits["test"].reset_index(drop=True)
            predictions = pd.read_csv(
                output / name / f"seed_{seed}" / "test_predictions.csv.gz"
            )
            assert predictions.group.tolist() == actual.group.tolist()
            for label, rows in actual.groupby(subgroup):
                if rows.group.nunique() < 3:
                    continue
                score = metrics(
                    rows,
                    predictions.loc[rows.index, "catboost"].to_numpy(),
                    task.higher_is_better,
                )
                subgroup_scores.append(
                    {"task": name, "subgroup": label, "seed": seed, **score}
                )
    pd.DataFrame(subgroup_scores).to_csv(output / "subgroup_metrics.csv", index=False)

    examples = output / "examples"
    examples.mkdir(exist_ok=True)
    build = json.loads(
        (Path(__file__).parent / "build_features_example.json").read_text()
    )
    for name in ("blender_cpu_samples_per_minute", "blender_gpu_samples_per_minute"):
        references = json.loads(
            (output / name / f"seed_{seeds[0]}" / "references.json").read_text()
        )
        # Most represented training-side condition, rather than maximizing a prediction.
        desc = descriptors[name]
        task = Task(
            **{**desc, "frame": pd.read_csv(prepared / f"{name}.csv.gz")}
        ).clean()
        splits, _ = split_task(task, seeds[0])
        fitted = pd.concat([splits["train"], splits["validation"]])
        condition = fitted.groupby(references["conditions"]).size().idxmax()
        build["conditions"][SELECTION[name][0]] = dict(
            zip(references["conditions"], condition, strict=True)
        )
    (examples / "build_features_with_render_conditions.json").write_text(
        json.dumps(build, indent=2)
    )
    example_scores = {}
    for profile in PROFILES:
        result = evaluate_build(output, seeds[0], build, profile)
        if result["total_performance_score"] is None:
            raise ValueError(
                f"Incomplete inference example: {profile}: {result['metric_errors']}"
            )
        (examples / f"{profile}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        )
        example_scores[profile] = result["total_performance_score"]
    example_metrics = result["component_predictions"]
    pd.DataFrame(
        [
            {
                "metric": metric,
                "prediction": values.get("value"),
                "reference": values.get("reference"),
                "normalized_score": result["metric_scores"].get(metric),
                "unit": values.get("unit"),
                "warnings": values.get("input_warnings"),
            }
            for metric, values in example_metrics.items()
        ]
    ).to_csv(examples / "all_component_predictions.csv", index=False)

    figure = output / "figures"
    figure.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    positions = np.arange(len(tested))
    ax.barh(
        positions - 0.18,
        tested.validation_MAPE,
        height=0.34,
        label="Validation: train-only selection model",
        color="#b5c4d6",
    )
    ax.barh(
        positions + 0.18,
        tested.MAPE,
        height=0.34,
        label="Unknown-model test: refit on train+validation",
        color="#2464a6",
    )
    for y, value in zip(positions + 0.18, tested.MAPE, strict=True):
        ax.text(value + 0.8, y, f"{value:.1f}%", va="center", fontsize=9)
    ax.set_yticks(positions, tested.target)
    ax.invert_yaxis()
    ax.set_xlim(0, max(tested.MAPE.max(), tested.validation_MAPE.max()) * 1.25)
    ax.set_xlabel("MAPE (%) — lower is better; mean of three fixed group splits")
    ax.set_title(
        "Selected CatBoost targets by PC component\nDifferent tasks are not a ranking of universal dataset quality; *RAM units unverified"
    )
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(figure / "catboost_by_part.png", dpi=170)
    plt.close(fig)
    adoption = "\n".join(
        f"| {metric} | {reason} |" for metric, reason in SELECTION.values()
    )
    report = f"""# 部品別CatBoost: 学習結果と総合スコア

10ターゲット×3 seedで30個の最終CatBoostを実際に学習・保存した。
各runで3候補をvalidationだけで選択し、設定・treesを固定してtrain+validationでrefitした。
学習はCPU、8 threads。既存Transformer、データ、収集システムは変更していない。

## 今回の未知型番評価

同型番の全scene・版・容量をまとめた約64/16/20の分割。
前回と異なるseed {seeds}を学習前に固定した。
validationはtrainだけの候補モデル、testはtrain+validationの最終モデル。
型番名・価格・順位・他のbenchmark結果を入力に使わず、train側だけで前処理を学習した。
多数のsceneを持つ型番が学習を支配しないよう、学習重みを型番ごとに均等化した。
3 seedは重複した反復で、独立した信頼区間ではない。
以前のデータ閲覧と設計判断は残るため、外部・将来世代への独立した精度保証ではない。

MAPEとmacro_MAPEとp95_APEは%。macroは型番等重み。Spearmanは同条件内の順位相関。
modelsは各seedでtestへ残った独立型番数の範囲。行数やscene数とは異なる。

{table(tested, columns)}

CPU R23は比較的良好だが、214型番の表に限られる。
GPU computeはGeekbench 5のAPI条件付きであり、BlenderやゲームFPSを表さない。
Blender GPUは平均誤差約61%、p95約201%、型番等重み約65%で、絶対スコア予測には不十分。
順位相関が高くても、値の精度や将来世代の安定性を保証しない。
SSDは約47%の誤差があり、精密な推薦へ強い重みで投入する段階ではない。
Blender GPUで特に外れた例を以下に示す。仕様照合、variant、backend条件などの原因は未確定であり、
testを見て該当型番を削除・設定変更して精度を良く見せることはしていない。

{table(gpu_outliers, ["seed", "group", "MAPE", "rows"])}

RAMは混合DDR世代での評価で、世代内の順位や未知DDR世代への精度とは別。
API別・RAM世代別の件数と順位はsubgroup_metrics.csvへ保存した。
selection regretは価格・互換性を含まない、同benchmark条件での性能だけの診断値である。

## データを採用した理由

別用途のデータ間で誤差が低い表を選ぶことを「最良」と呼ばない。
測定対象・版の識別・特徴・独立型番数を基準に選び、その用途での限界を評価した。

| metric | reason |
|---|---|
{adoption}

## 前回の全19タスク比較

以下は前回のseed 42/17/73の結果。CatBoostとTransformerは同じ分割で比較済み。
今回は分割と学習手順が変わるため、今回の列をこの表へ混ぜて改善率を計算しない。
selectedは今回再学習したターゲット。未選択は精度の大小だけを理由にしていない。

{table(earlier, old_columns)}

疑わしい5表、重複、feature-only仕様表、少数SPEC、別用途MLPerfは前回のdataset_audit.csvを参照。
2024 GPU表はbenchmark major版未確認、OpenBenchmarkingはsuite条件・単位が不完全。
RAMの単位は未確認。SSD出力はDisk Mark点でMB/s・IOPSではない。
既存仕様との照合ができなかったGPU等は除外され、すべての候補をカバーする結果ではない。

## 各部品と総合スコア

固定基準は各benchmark条件でtrain+validation内の型番中央値。testの実測値は基準に使わない。
実在PCではなく「基準セット」である。1つのreleaseとseedを固定し、同じ条件で比較する。
runtimeはseed {seeds[0]}を使う。リリース更新で基準が変わるため、点数を無条件に版間比較しない。
異なる用途profileの点数同士も比較しない。古いhardwareを含む基準100が、現行PCの標準性能を意味するわけではない。

```
高いほど良い指標: r = prediction / reference
低いほど良い指標: r = reference / prediction
metric_score = 100 * r
CPU = 100 * r_single^0.3 * r_multi^0.7
RAM = 100 * r_read^0.4 * r_write^0.4 * r_inverse_latency^0.2
GPU compute / GPU render / SSD / HDD = それぞれ対応するmetric_score
```

標準balanced_computeは `100 * r_single^0.15 * r_multi^0.35 * r_gpu_compute^0.50`。
CPU50%・GPU compute50%。CPU内はsingle30%・multi70%。
RAM/SSDは必要容量を満たす条件とし、精度の弱い速度予測を標準点へ加えない。

4部品を含むfull_components_experimentalは `100 * (CPU/100)^0.2 * (GPU_compute/100)^0.5 * (RAM/100)^0.15 * (SSD/100)^0.15`。
CPU rendering/GPU renderingには各Blender指標100%の別profileを用意した。
rendering profileは指定sceneの指標で、公式Blender全scene合計やPC全体の完了時間ではない。
重みは説明可能な好みの初期設定で、データから学習した処理時間比ではない。
100が基準、上限なし。147点でも実作業が47%速いとは解釈しない。

基準比と幾何平均は[SPEC公式の計算方法](https://www.spec.org/cpu2017/Docs/overview.html#metrics)を参考にした。
この部品合成・重みをSPECのPC性能モデルとして扱わない。

容量・互換性に違反すると点数なし。不明な条件も適合として扱わない。
必要指標が欠損しても重みを自動変更しない。異なるreference setや測定条件も混ぜない。
PSU/board/case/coolerは適合条件。実行時の互換性フラグは呼び出し側が検証して渡す。
熱制限、paging、CPU/GPU相互作用はこの合成式では学習していない。
価格は別のEA objectiveとし、予測精度と推薦選択regretを今後PC構成単位で評価する。

## 動作例

examples配下は架空の部品仕様で、実際に組み立て・測定したPCではない。
入力とAPI/scene条件、各部品の生予測・基準・正規化点数・警告を保存した。
標準点: {example_scores["balanced_compute"]:.2f}、4部品の実験点: {example_scores["full_components_experimental"]:.2f}。
この数値は実機の精度検証に使わない。

## ファイル

- results_by_part.csv / summary.csv / comparison.csv: 今回の全結果。
- all_datasets_previous_comparison.csv: 前回全19タスクの同分割モデル比較。
- subgroup_metrics.csv: GPU API別・RAM DDR世代別のtest診断。
- test_errors_by_hardware.csv: 型番・seed別の誤差。外れた型番も残す。
- task/seed_*/: finalモデル、validation候補、前処理、履歴、予測、基準値。
- examples/: 全部品の推論例と各profileの総合点。
- figures/catboost_by_part.png: 部品別のvalidationとtest。
- artifact_verification.json: 保存モデルの再読み込みと予測再現検証。
- Implementation/docs/catboost_training_ja.md: 設計理由と推論・学習コマンド。

CatBoostのvalidationとearly stoppingは[公式fit仕様](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit)に従った。
"""
    (output / "REPORT_JP.md").write_text(report)
    print(f"Report: {output / 'REPORT_JP.md'}; example scores: {example_scores}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
