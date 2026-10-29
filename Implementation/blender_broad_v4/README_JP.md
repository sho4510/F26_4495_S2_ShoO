# Blender Broad v4 — CPU/GPU・シーン別実測から学習するTransformer

**追加:** 未知GPUの測定データの確認・実測参照・仕様追加については `UNKNOWN_GPU_GUIDE_JP.md` と `unknown_gpu_tools.py` を参照してください。元データの型番が未登録でも測定値は保持していますが、仕様なしで未測定GPUの性能を正確に推定できるという意味ではありません。

## 変更した点

以前のv3はNVIDIA GPU / OPTIX / 7バージョン / 3シーン合計に限定していた。
本版では元ZIPを読み直し、CPUと全ての記録されたGPUバックエンド、全バージョン、
個々のシーンを保存する。1または2シーンだけの投稿も、測定値が有効なら採用する。
ただし「実測されていない部品の組み合わせ」にスコアを捏造していない。

これはBlenderのレンダリング測定モデル。PC全体・ゲーム・価格・互換性のシミュレータではない。
`configuration_id`は公開情報の構成指紋であり、完全なPC部品リストや物理マシンIDではない。
同じIDでも、未記録のマザーボード・冷却・実クロック・状態が違う場合がある。


## 今回の元ZIPで実際に変換した件数

|区分|件数|
|---|---:|
|元投稿|434,150|
|元の場面結果|1,328,264|
|保存した場面測定|1,325,867|
|samples/minuteの場面測定|1,037,582|
|旧形式の秒の場面測定|288,285|
|CPUの場面測定（両metric合計）|671,813|
|GPUの場面測定（両metric合計）|654,054|

modernで3結果以外の投稿554件から、
596件の有効シーン値を残した。
前v3の38,260は3シーン投稿の数であり、今回のシーン行数とは単位が異なる。
失敗結果1,513、選択機器不明65、無効測定7、完全一致重複812件の場面結果は学習用行にしない。
詳細はaudit.json。精度評価や全PC組合せ数ではない。

## ファイル

- prepare_dataset.py: 全スキーマを読み、シーン別測定値と構成を分離。
- data_pipeline.py: 学習用join、欠損マスク、train-only前処理、分割。
- performance_model.py: PyTorchの通常のTransformerEncoder。
- train_model.py: train / evaluate / plot / predict。
- sources/gpu_reference_specs_v3.csv: 前回の40 GPUプロファイル。新たに全CPU/GPUの仕様を確認したわけではない。
- data/all_scenes/samples_per_minute.csv.gz: 現行のシーン別throughput。
- data/all_scenes/render_time_seconds.csv.gz: 旧形式のrender_time_no_sync。秒単位。
- data/all_scenes/configurations.csv.gz: 測定されたselected devices、CPU環境、確認済み数値仕様。
- data/all_scenes/device_inventory.csv: 名称一覧。異なる表記が異なる製品とは限らない。
- data/all_scenes/audit.json: 実際の件数・出典・範囲。
- examples/local_configuration_specs.template.json: 自分の実機の分かる仕様を書く欄。空欄は埋めない。
- tests/: ソーステスト。学習済み重みは同梱しない。

## ターゲットは混ぜない

1行は一つの測定シーン。`target_value`は記録された測定値。

- samples_per_minute: samples/min、大きいほど速い。
- render_time_seconds: rawのrender_time_no_sync、seconds、小さいほど速い。

旧形式の秒を、無条件に1/tにして新しいBlenderスコアと同じ尺度だとは扱わない。
`number_of_samples`, `time_for_samples`, 実測render time、peak memoryは入力特徴にしない。
modernのsamples_per_minuteが不正なら、同じ投稿の約30秒という時間を代替正解にしない。

CPU、CUDA、OPTIX、HIP、METAL、ONEAPI、旧OPENCLの記録を保存する。
保存されることと、現在のBlenderがその古い方式を実行できることは別。
ベンチマーク結果が1シーンしかなくてもそのシーンの値はある。
欠損シーンを0として3シーン合計を捏造しない。
同じ条件の全シーン予測を合計する場合も、実測合計ではなく予測合計と表示する。

## 仕様が足りないデータ

CPUには公開投稿にあるコア・スレッド・ソケット等を使う。クロック・キャッシュ・RAMは
実際に分かる場合だけ入れる。コア数だけでは同世代/異世代のCPU性能を十分説明できない。
GPUには旧v3の40プロファイルをexact matchして使う。それ以外も削除せず、数値を欠損にする。
GPUモデル名をCUDAコア数に変換する、render memoryをVRAMとして読む、といった推測はしない。
AMD/Intelの名前をNVIDIA仕様へ変換しない。追加する事実は単位と出典を確認する。

数値欠損は、trainだけで計算した中央値で埋めると同時に欠損フラグを付ける。
一度も学習側で観測されなかった列は学習されない。後からRAM情報を渡しても、未学習の効果は分からない。
デフォルト推論は、GPU能力などが不足していれば`INSUFFICIENT_HARDWARE`として予測しない。
`--allow-low-evidence`は意図的な検証専用。精度の保証ではない。

## Transformer

入力は数値/欠損フラグと、backend・OS・Blender版・シーン/スクリプト条件・CPU/GPU区分。
GPUではさらにvendor・architecture・広い製品generationを補助カテゴリとして使う。
製品名、構成ID、価格、source、測定結果は予測入力ではない。
条件カテゴリは条件ごとのトークンへ変換する。製品名embeddingとは異なる。
FP32・帯域幅・VRAM・電力などの抽象数値が主特徴であり、architecture/generationだけから
性能を決めない。未学習または不明なGPUカテゴリはunknown embeddingになり、数値仕様が十分なら
予測を続ける。従って新GPU名そのものを覚えさせる設計ではない。
通常の多頭自己注意＋Feed-forward＋残差＋LayerNorm。
値の異なるシーンの関係を学ぶencoder回帰であり、文章生成のdecoderは不要。

## 1. 展開

```bash
cd ~/pcbuilds
[ -x .venv-blender/bin/python ] || python3 -m venv .venv-blender
source .venv-blender/bin/activate
mkdir -p Implementation
unzip -n ~/Downloads/Blender_Broad_v4_Source.zip -d Implementation
unzip -n ~/Downloads/Blender_Broad_v4_Data.zip -d Implementation
cd Implementation/blender_broad_v4
python -m pip install -r requirements.txt
```

動作しているPyTorchはそのまま使う。未導入なら一方だけをインストール。
2.10.0はテスト用固定版で、最新版という意味ではない。

```bash
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cpu
# または対応NVIDIAドライバーのある環境:
# python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cu128
python -m pytest -q
```

## 2. 件数確認

```bash
python -m json.tool data/all_scenes/audit.json
```

全行を消さずに保存したデータと、ある実験で採用する行は別。
チェックサムがない古い投稿もファイルには保存されているが、比較可能性が不明なので通常の学習では外す。
`--allow-unverified-context`で実験的に含められる。その場合同じscene名だけで等価と保証しない。

## 3. データ選択・分割だけ確認

```bash
python train_model.py train --datasets data/all_scenes \
  --metric samples_per_minute --coverage all --inspect-only
```

`--coverage all`: 仕様不足も欠損マスク付きで学習可能。ホストCPU情報だけでGPUを識別できるとは主張しない。
`--coverage informative`: CPUの報告コア/スレッド情報、GPUなら計算能力/帯域幅/VRAMがある行を利用。
これはベンダー制限ではない。外した行も元CSVには残る。初期実験ではこちらがデフォルト。
追加した仕様を使うには元ZIPからprepareを再実行する。

`--versions`を省略すると全記録バージョンが候補。最新と旧版のスコアを同一条件として平均しない。
`--backend`を省略するとCPUを含む全バックエンドが候補。

## 4. 学習

```bash
python train_model.py train \
  --datasets data/all_scenes \
  --metric samples_per_minute \
  --coverage informative \
  --split hardware \
  --out ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01 \
  --epochs 100 --patience 15 --batch-size 128 \
  --d-model 32 --heads 4 --layers 2 --device auto
```

仕様不足のデータも全て含めた実験は`--coverage all`に変更する。必要なら両者を比較する。
多いデータが必ず精度を上げるわけではない。

CPUとGPUは同じ元データを複製せず、学習時に分離できる。性能を決める仕組みと利用可能な
特徴が異なるため、候補比較には専用モデルを推奨する:

```bash
# GPU専用。抽象GPU仕様とarchitecture/generationを利用。
python train_model.py train --datasets data/all_scenes \
  --metric samples_per_minute --coverage informative --device-kind GPU \
  --split hardware --out ../results/experiments/transformers/blender_broad_v4_runs/gpu_transformer --device auto

# CPU専用。GPU行を混ぜず、CPU topologyを利用。
python train_model.py train --datasets data/all_scenes \
  --metric samples_per_minute --coverage informative --device-kind CPU \
  --split hardware --out ../results/experiments/transformers/blender_broad_v4_runs/cpu_transformer --device auto
```

Web/APIから新しいGPUを渡す場合も製品名はモデル入力にしない。信頼できるFP32、帯域幅、
VRAM、電力、CUDA/RTコア、RT対応数を入力し、分かる場合だけvendor、architecture、generationを付ける。不明カテゴリは
`UNKNOWN`でよいが、主要な抽象数値が不足する場合は通常の予測を拒否する。

未知architectureの診断ではカテゴリが大きな外れを生む場合がある。比較実験には
`--hardware-categories none|architecture|all`を使う。`all`を使う場合は、数値fallbackも学習させる
`--hardware-category-dropout 0.2`のような設定を検証する。値は固定の推奨精度ではなく、必ず同じ
hardware foldで数値-onlyモデルと比較する。

仕様を組合せごとに毎回ネットワーク取得しない。正規化した部品SKUをキーにローカルcatalog/cacheを
先に検索し、未登録SKUだけを一度取得・検証して、取得日時・単位・source URLと一緒に保存する。
同じGPUが多数のPC候補に含まれても同じ仕様レコードを再利用する。ネットワーク失敗、曖昧な型番、
不完全な仕様は推測で埋めず`INSUFFICIENT_HARDWARE`として保留する。価格は変動情報なので別cacheとし、
物理仕様の更新周期と混ぜない。
旧形式の時間は別モデル:

```bash
python train_model.py train --datasets data/all_scenes \
  --metric render_time_seconds --coverage informative \
  --out ../results/experiments/transformers/blender_broad_v4_runs/legacy_time_01 --device auto
```

時間モデルはsecondsを出し、小さい方が良い。throughputモデルの予測と足さない。

diagnostic用に`--max-configurations 150 --epochs 2`を付けて動作確認できる。
これは意図的なサブセットで、全データ精度の証拠ではない。

## 5. 何をテストするか

- `--split hardware`(default): 選択された計算デバイスのファミリーを隠す。同じGPUの古い版も混ぜない。
  同じ多デバイス測定に参加したハードウェアは連結したグループにして分割。
  既知GPUはv3 family情報、他は正規化名。全CPUの系統・別名を検証した分類ではない。
  GPU測定のhost CPUはこのグループに含めないため、全構成要素が未知という試験ではない。
- `--split configuration`: 記録された構成の指紋を隠す。既知の部品が別構成で再登場することは許す。
  完全なPC情報がないため、未観測のマザーボード等まで異なることは保証できない。
  localのphysical_system_idを指定すると同一実機の変種を一緒に分ける。

同一投稿の別シーンが別splitへ漏れた場合はその投稿を実験から外す。
中央値もencoderもTRAINからだけ作る。validationでcheckpointを選ぶ。TESTは学習中に評価しない。
unsupported software contextの行は精度計算から除外して、除外数を報告する。
比較は同じ範囲・同じscene/metric/unitを用いる。繰り返しtestを見て最良だけ選ばない。

## 6. 表示・最終評価

```bash
python train_model.py plot --run ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01 --split validation
xdg-open ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01/figures/validation_macro_log_mae.png
python train_model.py evaluate --run ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01 --split test
python train_model.py plot --run ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01 --split test
python -m json.tool ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01/test_metrics.json
```

MAEの単位はmetricに従う。MAPEは正解率でも信頼区間でもない。
同じ表にsceneごとのtargetがあるので、CPU/GPUやbackend別の誤差も見る。
`by_backend`と`by_coverage`を保存する。

## 7. 自分の測定を追加

実際のBlender BenchmarkのCPU/GPU実行結果をJSONで保存する。
CLIの引数は同梱READMEおよび`benchmark-launcher-cli --help`、
`benchmark-launcher-cli benchmark --help`で確認する。実行方法を確認せず、
別のタイマーをsamples/minuteと名付けない。

新コードは次のネイティブJSONを受け付ける:
- Open Dataのsubmission wrapper (`data`配列/旧dict)
- ネイティブscene-result dict
- ネイティブscene-result dictの配列
- それらのJSONL、および元ZIP

```bash
python prepare_dataset.py \
  --local-json ~/Downloads/my_actual_benchmark.json \
  --specs sources/gpu_reference_specs_v3.csv \
  --out data/local_measured
```

実際に記録した追加仕様を付ける場合は、次の形でラップする:

```python
import json
from pathlib import Path
native=json.loads(Path('my_actual_benchmark.json').read_text())
# ネイティブscene配列の場合。既にsubmission wrapperならそれをそのまま使う。
record={'data':native, 'physical_system_id':'my_local_machine_01'}
record['configuration_specs']=json.loads(Path('my_actual_specs.json').read_text())
Path('my_actual_benchmark_with_specs.json').write_text(json.dumps(record))
```

`my_actual_specs.json`は例の空テンプレートを使い、実際の値だけ記入する。
シーン途中のpeak memoryはRAM/VRAM容量ではない。
`physical_system_id`は追跡/分割用でモデルに入らない。公表したくないシリアル番号は使わない。

公開データと追加データを一緒に学習:

```bash
python train_model.py train \
  --datasets data/all_scenes data/local_measured \
  --metric samples_per_minute --coverage informative \
  --split configuration --out ../results/experiments/transformers/blender_broad_v4_runs/public_plus_local --device auto
```

同じnative resultは同じfingerprintで一回だけ使う。収集経路を変えて件数を増やさない。
同じ公開観測に後から情報を足した重複は、最初の観測を優先する。仕様の改良はfact catalogを
直して再抽出する方がよい。違う場面/版/設定の値を無条件に混ぜない。

**組合せの実測なしにCPU結果とGPU結果をcross joinし、その組合せの正解を足して作らない。**
localで同じPCのRAMやGPU等を実際に変更し、同じ条件で測定した対応行を集めれば、
その条件での組合せ効果を学習する可能性がある。1台の測定を増やすだけでは全PCへの汎化は検証できない。

## 8. 予測・EA接続

```bash
python train_model.py predict --run ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01 \
  --inputs ../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01/prediction_inputs.csv \
  --output predictions.csv
```

`predicted_value`, `unit`, `higher_is_better`, `status`, `notes`を返す。
版・scene checksum・script checksum・backend・OSを固定して候補を比較する。
GPU仕様が不足する行はデフォルトで予測しない。CPUには粗い情報という注意を付ける。
予測を返しても、互換性やVRAM不足による実行失敗、中古品の健全性は保証しない。
OOM等の失敗は今回の回帰ラベルから除外しており、動作可否を予測するモデルではない。

```python
from pathlib import Path
import pandas as pd
from train_model import load_bundle,predict_dataframe
bundle=load_bundle(Path('../results/experiments/transformers/blender_broad_v4_runs/broad_transformer_01'),device='cpu')
inputs=pd.read_csv('candidate_features.csv',keep_default_na=False,
    dtype={'blender_version':str,'blender_build_hash':str,'script_label':str})
result=predict_dataframe(bundle,inputs)
```

API価格は別テーブル。モデルを一度読み、同じ測定条件の性能予測をキャッシュし、
EAが互換性・予算・現在価格と一緒に比較する。値下がりだけで性能モデルを再学習しない。
この配布物はEA・価格API・互換性エンジン自体を実装しない。

## 情報源と検証範囲

公開データ: https://opendata.blender.org/about/ と元ZIPのCC0ライセンス。
GPU/CPU実行: https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html
Transformer: https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html
分割・前処理: https://scikit-learn.org/stable/modules/cross_validation.html

元ZIPの再抽出、ソーステスト、限定サンプルでの2epoch CPU動作確認、保存/読込/予測/plotを確認。
学習済み重みは配布しない。CUDA・新実機測定・全データ学習の予測精度は未確認。
40プロファイル以外のGPU詳細仕様および全CPUのクロック/cache等は未補完。
