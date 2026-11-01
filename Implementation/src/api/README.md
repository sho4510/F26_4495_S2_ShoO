# Prediction API

このディレクトリは、フロントエンドからローカルの性能予測処理を呼び出す
FastAPI 層です。

重要な点として、`prediction_model_api.py` が別の「モデルAPI」へ HTTP
リクエストを送るわけではありません。同じ Python プロセス内で
`runtime/model_inference.py` の `ComponentPredictor` を直接呼び出します。
HTTP API は入口、runtime は推論処理、`model/weights` は学習済み重みです。

## 性能予測の全体フロー

```mermaid
flowchart TD
    A[Browser: frontend/app.js] -->|JSON| B[frontend/api.php]
    B -->|POST /api/predict| C[api/prediction_model_api.py]
    C --> D[Pydantic: 入力形式・範囲を検証]
    D --> E[runtime/model_inference.py<br/>ComponentPredictor.evaluate]
    E --> F[encoder.json<br/>入力の数値化・正規化]
    E --> G[references.json<br/>同じベンチマーク条件の基準値]
    E --> H[catboost.cbm<br/>各コンポーネント性能を予測]
    F --> H
    G --> H
    H --> I[scorer/component_scoring.py<br/>基準値を100として正規化・集約]
    I --> J[予測値・部品スコア・総合スコア・警告]
    J -->|JSON response| B
    B --> A
```

処理をコード単位で見ると、次の順番です。

1. `frontend/app.js` が選択された部品、仕様、用途プロファイル、必要容量、
   互換性確認を JSON にします。
2. `frontend/api.php?action=predict` がその JSON をローカル FastAPI の
   `POST /api/predict` へ中継します。PHP はモデルを実行しません。
3. `PredictionRequest` がフィールド名、型、値の範囲を検証します。
4. `ComponentPredictor.evaluate()` が CPU、GPU、RAM、SSD、HDD のうち、
   入力された部品に対応する CatBoost モデルを選びます。
5. `predict_rows()` が `encoder.json` と `references.json` を使って入力を整え、
   `catboost.cbm` からベンチマーク値を予測します。
6. `score_build()` が各予測値を固定基準値 `100` に対する相対スコアへ変換し、
   選択した用途プロファイルの重みで幾何平均します。
7. API が個別予測、部品別スコア、総合スコア、検証結果、警告を JSON で返し、
   PHP がそのままブラウザへ返します。

同じ入力の予測結果は runtime 内でキャッシュされます。API が現在使用するのは
`model/weights/catboost_components_20261026` の CatBoost 重みです。
`transformer.pt` は比較研究用であり、この API の本番推論フローからは呼ばれません。

## 商品検索の別フロー

商品検索と性能予測は別の処理です。

```text
Browser
  -> frontend/api.php?action=search
  -> GET /api/search
  -> SerpAPI / Google Shopping（商品名・価格）
  -> catalog/feature_catalog.py（ローカル仕様候補との照合）
  -> Browserで候補を選択
  -> POST /api/predict（ここで初めて性能を予測）
```

`serp_api.py` が取得する価格や商品名だけから性能を決めることはありません。
予測には、ローカルカタログとの一致結果またはユーザーが入力した物理仕様が必要です。

## ファイル

- `prediction_model_api.py`: FastAPI アプリ、入力検証、エンドポイント、runtime 呼び出し。
- `serp_api.py`: SerpAPI の Google Shopping 検索、結果整形、短時間キャッシュ。
- `../runtime/model_inference.py`: CatBoost の入力変換、重みの読み込み、予測の統合処理。
- `../scorer/component_scoring.py`: 個別予測の正規化、用途別集約、制約判定。
- `../model/weights/`: 学習済み CatBoost / Transformer 重みとエンコーダー情報。
- `../catalog/feature_catalog.py`: 商品名をローカル仕様候補へ対応付ける処理。

## エンドポイント

| Method | Path | 役割 |
|---|---|---|
| `GET` | `/api/health` | モデルと検索サービスの状態 |
| `GET` | `/api/model` | 入力フィールド、用途プロファイル、検証精度 |
| `GET` | `/api/example` | デモ用の入力データ |
| `GET` | `/api/catalog` | ローカル仕様データの検索 |
| `GET` | `/api/search` | SerpAPI による商品・価格検索 |
| `POST` | `/api/predict` | 部品性能と総合スコアの予測 |

## `/api/predict` の最小例

```json
{
  "profile": "cpu_compute",
  "features": {
    "CPU": {
      "cores": 8,
      "threads": 16,
      "base_mhz": 3800,
      "boost_mhz": 4700,
      "cache_l3_kb": 32768,
      "tdp_w": 105,
      "vendor": "amd",
      "segment": "Desktop"
    }
  },
  "available": {"ram_gb": 32, "vram_gb": 0, "storage_gb": 1000},
  "required": {"ram_gb": 16, "vram_gb": 0, "storage_gb": 500},
  "compatibility": {
    "socket": true,
    "memory": true,
    "pcie": true,
    "case_fit": true,
    "psu": true,
    "cooling": true
  }
}
```

CPU の個別予測は返せますが、総合スコアは必要な性能指標と制約情報が不足すると
`null` になります。その場合はレスポンスの `status`、
`missing_weighted_metrics`、`unverified_constraints` を確認してください。

## 起動と確認

リポジトリのルートから FastAPI を起動します。

```bash
python -m uvicorn Implementation.src.api.prediction_model_api:app --host 127.0.0.1 --port 8000
```

別のターミナルで PHP フロントエンドを起動します。

```bash
php -S 127.0.0.1:8080 -t Implementation/src/frontend
```

ブラウザでは `http://127.0.0.1:8080/` を開きます。API 単体は次でも確認できます。

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/model
```

`api.php` は安全のため、ローカルAPIだけへ接続します。ローカルのポートなどを
変える場合は `PREDICTION_API_URL` を設定してください。外部ホストは許可されません。

## レスポンスの読み方

- `component_predictions`: モデルが出した元のベンチマーク予測値。
- `metric_scores`: 各予測値を基準 `100` に変換した相対値。
- `component_scores`: CPU、GPU、RAM、SSD、HDD 単位の集約値。
- `total_performance_score`: 選んだ用途プロファイルに対する推薦用の総合値。
- `quality_evidence`: モデルの検証精度。
- `warnings`: 学習範囲外の値や実験的評価に関する注意。
- `status`: 総合スコアを表示できるか、制約や入力が不足しているかを示す状態。

`total_performance_score` は実測したPC全体性能ではありません。異なる構成を同じ用途と
同じ基準セットで比較するための、実験的な推薦スコアです。
