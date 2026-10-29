# 部品別CatBoostと総合スコア

取得済みのデータだけを使う。Web収集システムは復元していない。

## データを選んだ理由

「別の用途でも誤差の最小の表を使う」という選び方はしない。

| 部品・用途 | 採用データ | 理由・制限 |
|---|---|---|
| CPU single / multi | Cinebench R23、214型番 | 版が明確。singleとmultiを分ける。対象型番は少ない |
| CPU/GPU rendering | Blender samples/min | Cyclesの直接ラベル。scene・版・backend・OSを維持。誤差が大きくても別用途のスコアで置き換えない |
| GPU compute | Geekbench 5の2022 snapshot | benchmark世代を識別できる。CUDA/Metal/OpenCL/Vulkanは別条件。2024 snapshotはmajor版未確認なので標準採用しない |
| RAM | PassMark snapshotのread/write/latency | 手元で使える唯一の表。単位・host CPU・channels・timingsが不完全で実験用 |
| SSD/HDD | Disk Mark、媒体別 | 手元で使える表。MB/sやIOPSと呼ばない。controller/NANDなどが欠ける |

PassMark CPU/GPU、古いCPU rating、legacy Blender、OpenBenchmarkingも前回比較表に残す。
未確認の版・異なる用途・混合条件を理由に、標準スコアのターゲットには選ばない。
品質が疑わしいKaggle表や、独立hardware数が不足するSPECの手元sampleは採用しない。

## 学習と評価

```bash
.venv/bin/python -m Implementation.component_experiments.catboost_train \
  --output Implementation/results/catboost_selected_new_run

.venv/bin/python -m Implementation.component_experiments.catboost_report \
  --output Implementation/results/catboost_selected_new_run
```

- 前回とは異なる固定seed 20261026/20261027/20261028。型番単位の約64/16/20分割。
- 同型番の全scene・版・容量は一つの分割に保つ。仕様が全欠損の行は対象外。
- 深さ4/6/8の3候補。最大600 trees。validationでearly stoppingと候補選択を行う。
- 候補の比較は型番を等重みとしたlog絶対誤差。学習重みも型番単位で均等化。
- 設定とtreesを固定してtrain+validationで再学習し、未使用のtestで一度評価する。
- validation列はtrainだけの候補モデル、test列はtrain+validationの最終モデル。
- 製品名、価格、順位、他のbenchmarkスコアは入力にしない。正規化は学習側だけ。
- 新しい分割も、過去に閲覧したデータの内部検証。将来の新architectureや未知PC構成の外部検証ではない。
- 3 seedは重複のある反復で、独立した信頼区間ではない。精度を見てモデルを選び直していない。

各task/seedフォルダに`catboost.cbm`、`encoder.json`、`model_info.json`、
`references.json`、`selection.json`、候補ごとの学習履歴、予測CSVを保存する。
`validation_selected.cbm`と`selection_encoder.json`はvalidation結果の再現用。

## 総合スコアの定義

各測定条件について、train+validation内の型番中央値を基準として固定する。
基準セットは実在する1台のPCではない。リリース・seed・benchmark条件をそろえる。
推論にはseed 20261026を固定して使う。複数seedのモデルを混ぜた平均を、未知型番testの結果として使わない。

```
高いほど良い指標: r = 予測値 / 基準値
低いほど良い指標: r = 基準値 / 予測値
各指標の点数 = 100 * r
総合 = 100 * exp(sum(weight * log(r)))
```

基準100、上限なし。候補リストの最小最大値を使わないため、候補を追加しても点数は変わらない。
同じprofile・条件・基準セットで候補を比較する。異なるprofileやrelease間の点数は直接比較しない。
固定基準比と幾何平均は[SPECの計算方法](https://www.spec.org/cpu2017/Docs/overview.html#metrics)を参考にした。
CPU/GPU/RAM/SSDへの重みは本プロジェクトの設計であり、SPECのPC総合スコアではない。

| プロファイル | 重み | 目的 |
|---|---|---|
| balanced_compute（標準） | CPU 50%・GPU compute 50%。CPU内はsingle30%・multi70% | CPU/GPU計算用途の推薦指標。ゲームFPSやPC全用途の実測性能ではない |
| cpu_compute | single30%・multi70% | CPU重視 |
| cpu_render | Blender CPU 100% | 固定scene条件のCPU Cycles |
| gpu_render | Blender GPU 100% | 固定scene条件のGPU Cycles。現モデルの誤差は大きい |
| full_components_experimental | CPU20%・GPU compute50%・RAM15%・SSD15% | 4部品を含む実験用。標準推薦にはしない |

RAM内はread40%・write40%・inverse latency20%。HDDは別の表示指標で標準合成へ入れない。
同じ値なら各部品100点。CPU20%/GPU50%などの重みは好みを表す初期設定で、
測定した処理時間比ではない。RAM/SSDの誤差が大きいため標準では容量条件を優先する。
重みを誤差の逆数などから自動算出しない。予測しやすさと用途の重要性は別である。

容量不足、互換性不適合は総合点なし。不明な互換性も適合として扱わない。
必要指標が欠けた場合は残りの重みを勝手に増やさない。
0 GBのVRAM要件も明示できるため、CPU用途でGPUを必須にする設計ではない。
PSU/board/case/coolingは適合条件とし、価格やブランドを性能加点しない。
互換性フラグは別の部品適合処理が供給する。このモジュールだけでBIOS等を判定しない。

この点数は推薦用utilityであり、実際の所要時間や「何%速いPC」を意味しない。
CPU/GPUの相互作用、RAM不足時のpaging、熱・電力制限を再現する学習済みPCモデルではない。
価格は性能と別のEA objectiveにする。予測に対する校正済み信頼区間はまだない。

## 推論して全パーツと総合点を表示

```bash
.venv/bin/python -m Implementation.component_experiments.evaluate_build \
  --bundle Implementation/results/production/catboost_components_20261026 \
  --input Implementation/component_experiments/build_features_example.json \
  --output Implementation/results/build_prediction.json \
  --profile balanced_compute
```

入力例は架空の仕様・適合フラグで、実測PCではない。実際の仕様と必要容量で置き換える。
`features`はCPU/GPU/RAM/SSD/HDD別の物理特徴、`conditions`はmetric別のAPI/scene/OS指定。
Blenderの条件は複数あるため、`references.json`の完全なcontextとOSを明示する。
結果フォルダの`examples/build_features_with_render_conditions.json`には条件付きの例も保存する。
Blenderの出力はscene別であり、公式の全scene合計スコアと同一ではない。
GPU computeは対応するAPIの実行結果だけを比較する。未対応APIへ値を流用しない。
`component_predictions`に生スコア・基準値・単位・条件・入力警告、
`metric_scores`に正規化値、`component_scores`に部品別合成値、`total_performance_score`に総合値が入る。

予測値がすでにある場合は、`scoring`モジュールへ同形式の`metrics`を渡せる。
`--weights`で明示的なJSON重みへ変更できる。基準セット不一致や欠損も報告する。

```bash
.venv/bin/python -m Implementation.component_experiments.scoring \
  --input predicted_metrics_and_constraints.json --output score.json \
  --profile full_components_experimental
```

生スコアだけの推論は`catboost_predict --run-dir ... --input features.csv --output predictions.csv`。
API/categoryが未知、数値が学習範囲外、単位未確認などを警告として出す。
これらは精度が分かったことを意味せず、仕様が全欠損・条件不一致なら値を返さない。

CatBoostの設定は[公式fit API](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit)を参照した。
