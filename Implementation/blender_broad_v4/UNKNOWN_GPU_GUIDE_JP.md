# Blender Broad v4 — 未知 GPU 対応と元データの扱い

**重要:** 未知 GPU のベンチマーク行を保存できることと、未測定の未知 GPU の性能を予測できることは別です。

- 公開アーカイブの実測行は、CPU/GPU/複数のGPUバックエンドを含むシーン別形式に変換します。3シーンが揃う必要はありません。
- `LOW_HARDWARE_EVIDENCE` のGPU測定は削除されません。`data/all_scenes/` に残ります。
- 仕様表に存在しないGPUでも、**実測済みであれば**同じ測定条件の中央値を参照できます（`unknown_gpu_tools.py contexts` / `lookup`）。これはニューラルネットワークの予測値ではありません。
- **未測定のGPU**も、正確なハードウェア仕様を別資料から取得・結合できればTransformerの入力候補になります。ただし新世代等の汎化精度は検証が必要です。
- **実測も仕様もないGPU**は、信頼できる性能スコアを与えられません。製品名や価格から能力を創作せず、`INSUFFICIENT_HARDWARE`を返します。

## 1. セットアップ

ソース・データの2つのZIPを、同じディレクトリへ展開してください。

```bash
cd ~/pcbuilds
[ -x .venv-blender/bin/python ] || python3 -m venv .venv-blender
source .venv-blender/bin/activate
mkdir -p Implementation
unzip -n ~/Downloads/Blender_Broad_v4_Source_Unknown_Tools.zip -d Implementation
unzip -n ~/Downloads/Blender_Broad_v4_Data_Refresh.zip -d Implementation
cd Implementation/blender_broad_v4
python -m pip install -r requirements.txt
python -m pytest -q
```

**元の `opendata-latest.zip` は、`train_model.py`に直接渡さないでください。**
加工済みの`data/all_scenes/`を使うか、先に`prepare_dataset.py`で変換してください。

## 2. データの処理と未知 GPU の一覧

```bash
python -m json.tool data/all_scenes/audit.json
python unknown_gpu_tools.py report --data data/all_scenes --limit 200 --out reports/unknown_gpu_specs_template.csv
```

このCSVは**仕様を自動推測するものではありません**。空欄の技術仕様はメーカー等の根拠を確認して手動で埋めます。曖昧な型番、ノート用SKU、VRAMバリエーションは混同しないでください。

## 3. 仕様が分からないGPUでも、実測済みなら参照できる

```bash
python unknown_gpu_tools.py contexts --data data/all_scenes \
  --device 'NVIDIA GeForce RTX 3080' --metric samples_per_minute \
  --out reports/rtx3080_contexts.csv
```

出力から比較したい**同一コンテキストの** `context_key`、`os`、`backend`を選んでください。

```bash
python unknown_gpu_tools.py lookup --data data/all_scenes \
  --device 'NVIDIA GeForce RTX 3080' --metric samples_per_minute \
  --context-key 'ここに実際のcontext_key' --os '実際のOS文字列' --backend OPTIX
```

これは、**同じGPU+測定条件+OSの公開測定の中央値**です。あなたの候補PCを物理測定したものではありません。
**未知ハードウェアの精度を評価するときは、テストGPUのベンチマーク結果を参照してはいけません**。それはデータ漏洩になります。上記のlookupは実アプリでの参照用です。

## 4. 新GPUを仕様表へ追加する

`reports/unknown_gpu_specs_template.csv`に、正確な製品名、FP32 TFLOPS、メモリ帯域幅、VRAM、仕様の根拠URLなどを記録してください。確認できない仕様は空欄のままとし、完了した行だけを別CSVに抽出します。

```bash
python unknown_gpu_tools.py merge-specs \
  --base sources/gpu_reference_specs_v3.csv \
  --extra reports/my_verified_new_gpu_specs.csv \
  --out sources/gpu_specs_extended.csv
```

元ZIPを再処理して仕様を結合し直します。

```bash
python prepare_dataset.py \
  --input ~/pcbuilds/Implementation/data/raw/blender/opendata-latest.zip \
  --specs sources/gpu_specs_extended.csv --out data/extended_gpu_specs
```

その後、独立の出力ディレクトリを指定して学習します。

```bash
python train_model.py train --datasets data/extended_gpu_specs \
  --metric samples_per_minute --coverage informative --split hardware \
  --out ../results/experiments/transformers/blender_broad_v4_runs/extended_01 --device auto --epochs 100
```

## 5. 仕様不足の測定を含めた実験

```bash
python train_model.py train --datasets data/all_scenes \
  --metric samples_per_minute --coverage all --split hardware \
  --out ../results/experiments/transformers/blender_broad_v4_runs/broad_all_01 --device auto --epochs 100
```

`--coverage all`は欠損フラグ付きの学習を試せますが、GPUを特定する物理能力がない候補を正確に予測できるわけではありません。予測時は低証拠の候補に原則`INSUFFICIENT_HARDWARE`を返します。`--allow-low-evidence`は研究用の明示的な例外です。

## 6. 生データと予測モデルの違い

- `prepare_dataset.py`: 収集済み測定の整形（正解の数値と条件を保存）
- `unknown_gpu_tools.py`: 未照合GPUの一覧、実測参照、検証済み仕様の結合
- `train_model.py`: 仕様と実測の関係を学習するTransformer
- `data_pipeline.py`: データを分割し、学習側のみで正規化/欠損補完
- `performance_model.py`: PyTorch Transformer Encoder

Blender Open Dataの実測スコアはCPUまたはGPUのCyclesレンダリング指標であり、架空の完全PC構成の実測値ではありません。
