# PC Performance Prediction Model – Current Progress

## Run the frontend and backend

The application uses a local Python/FastAPI backend and a PHP frontend. The
following commands are intended for Ubuntu or Windows 11 with WSL2 Ubuntu.
The complete laptop setup and troubleshooting commands are in
[`LAPTOP_SETUP.md`](LAPTOP_SETUP.md).

### 1. Install system packages

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip php-cli
```

### 2. Create the Python environment

Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r Implementation/requirements.txt
```

### 3. Initialize the local compatibility catalog

```bash
python -m Implementation.src.catalog.specification_import \
  --input Implementation/data/catalog/manufacturer_verified_specs.json
python -m Implementation.src.catalog.specification_import \
  --input Implementation/data/catalog/manufacturer_research_20261130.json
```

This creates the local runtime database at
`Implementation/data/catalog/component_specs.sqlite3`.

### 4. Start the backend

Keep the first terminal open:

```bash
source .venv/bin/activate
python -m uvicorn Implementation.src.api.prediction_model_api:app \
  --host 127.0.0.1 --port 8000
```

Check the backend from another terminal if needed:

```bash
curl http://127.0.0.1:8000/api/health
```

`model_ready: true` confirms that the saved CatBoost models loaded correctly.

### 5. Start the frontend

Open a second Ubuntu/WSL terminal and run the following commands. The server
command must be entered as one line:

```bash
cd Implementation/src/frontend
PREDICTION_API_URL=http://127.0.0.1:8000 php -d allow_url_fopen=1 -S 0.0.0.0:8081 -t .
```

Open the following URL in the Windows or Linux browser:

```text
http://localhost:8081/index.php
```

### Candidate collection provider

The custom local provider is enabled by default. Its initial search reuses
previously saved candidate snapshots and the local specification database,
without commercial API calls:

```bash
export CANDIDATE_PROVIDER=local
```

It cannot discover an entirely new product and its saved prices can become
stale. When `SEARCHAPI_KEY` is set, missing categories or refreshes can use a
bounded automatic fallback of up to 16 commercial requests. Set the following
only if you want SearchAPI to perform the entire initial collection as well:

```bash
export CANDIDATE_PROVIDER=searchapi
export SEARCHAPI_KEY='YOUR_SEARCHAPI_KEY'
```

Do not commit the key or place it directly in a Git remote URL.

## 1. Datasets for Performance Prediction

The system uses **five datasets** to train **10 prediction models**, covering different PC components and performance metrics.

| Dataset | PC Component | Performance Metrics | Number of Models |
|---|---|---|---|
| Cinebench R23 CPU | CPU | Single-core and multi-core performance | 2 |
| Blender Open Data | CPU / GPU | CPU rendering and GPU rendering | 2 |
| Geekbench GPU 2022 | GPU | GPU compute performance | 1 |
| PassMark RAM | RAM | Memory latency, read speed, and write speed | 3 |
| PassMark SSD/HDD | SSD / HDD | SSD Disk Mark and HDD Disk Mark | 2 |
| **Total** | | | **10** |

### Model Organization

- The system uses **10 separate prediction models**, each trained on its corresponding dataset and performance metric.
- Some models evaluate overlapping components, such as CPU and GPU performance, to provide multiple perspectives and reduce dependence on a single benchmark.
- Although the models use different training data, they share the same underlying architecture.
- The models are separated by dataset and performance metric rather than combining all datasets into a single prediction model.

### Why Multiple Datasets?

Initially, the system used Blender Open Data to predict CPU and GPU rendering performance.

However, rendering performance alone is insufficient to evaluate overall PC performance.

Therefore, additional datasets were introduced to cover:

- CPU single-core and multi-core performance
- GPU compute and rendering performance
- RAM latency and read/write performance
- SSD and HDD storage performance

This approach provides broader performance coverage across major PC components.

## 2. Model Architecture

### Transformer → CatBoost

Initially, the prediction models used a **Transformer-based architecture**.

After comparing the prediction performance of Transformers and CatBoost, CatBoost achieved better results in our experiments.

Therefore, the architecture was changed from **Transformer to CatBoost**.

### evaluation criteria
There are mainly three way to evalaute model accuracy
MAE
loss L2
MAPE

and I choose MAPE, because it doesn't normalize initial value like 10000 -> 9950 and 100 -> 50 (MAE and loss L2 foucs on only change value in this case, it's 50)
MAPE can take these different 50% and 0.005% in terms of denominator, so it fits current pc performance datasets. 

### Why CatBoost?

- Performs well on structured tabular datasets.
- Effectively learns nonlinear relationships between numerical and categorical features.
- Handles complex interactions among hardware specifications.
- Achieved better prediction accuracy than the Transformer in our experiments.

**Current architecture:** 10 independent CatBoost models trained on different performance metrics.

Model definitions, CatBoost/Transformer weights, and the per-component accuracy
table are documented in [`src/model/README.md`](src/model/README.md). Runtime
inference is consolidated in `src/runtime/model_inference.py`; scoring and local
specification lookup are separated into `src/scorer/` and `src/catalog/`.

### how to fetch candidates components at once?
-> I thought fetching candidates pc components every after EA phase is not efficient in terms of API cost and the number of plausible pc components is not so many. 
so, this system fetched all possible pc components info at once, then start EA and screening for compatibility.

## entire flow
** 1.display search page**
** 2.the local candidate API reuses saved offers; optional SearchAPI discovers new products**
** 3.fetch additional specification information based on phase2 pc components candidates and send it to validator**
** 4.build candidates pc using EA model**
** 5.validator check those cadidates compatibility based on fetched additional specification**
** 6.catboost prediction model**
** 7.prediction accuracy is lower than criteria this system remove that candidate or use official score instead of trusting prediction model**
** 8.combine pc performance score with total pc price(their weight is determined by user preference or fixed)**
** 9.return compound evaluation and price as multiple candidates to search page**

## 3. Current Limitations and Unresolved Issues

### 3.1 compatibility verifier needs additional information through serpAPI or something else

**Problem:** current verifier barely check if it is compatible or not using existing datasets or fetched info from google shpopping information, so it is not enough to determine if candidates are compatible or not

For examle, motherboard needs to check CPU type, case size and power supply pin type so on. -> how to fetch these information efficiently? like serpAPI can fetch googleshopping, so I don't need to fetch dynamic data from each websites over and over. 

### 3.2 Prediction Accuracy for Unknown Components

**Problem:** Prediction accuracy is sometimes unstable for previously unseen PC components.

The models may perform well on familiar hardware but produce larger errors when predicting hardware specifications that differ significantly from the training data.

**Possible improvements:**

- check plausible scope by measuring prediction value using different random seeds and check 90 percentiles
- still thinking... 

### 3.3 PC Component Exploration Model

**Status: Not yet implemented**

The system still requires an exploration model capable of:

1. Fetching available PC components and their specifications from external sources.
2. Generating different PC component combinations.
3. Checking compatibility between components.
4. Predicting the performance of each valid combination using the trained CatBoost models.
5. Exploring new combinations to optimize performance, price, and other constraints.

### 3.4 PC Recommendation System

**Status: Not yet implemented**

The recommendation system will use the predicted performance scores and the results of component exploration to suggest PC configurations.

Potential recommendation criteria include:

- User budget
- Intended usage (gaming, rendering, productivity, etc.)
- Predicted component performance
- Hardware compatibility
- Price-to-performance ratio

## 4. Current Development Status

| Feature | Status |
|---|---|
| Dataset collection and preparation | Completed for the current 10 metrics |
| 10 performance prediction models | Implemented |
| Transformer vs. CatBoost comparison | Completed |
| CatBoost architecture adoption | Implemented |
| CPU, GPU, RAM, SSD, and HDD prediction coverage | Implemented |
| Combining Component Performance Scores | distribute weights by users objectives and some fixed options like GPU performance or CPU performance |
| Improved prediction for unseen hardware | Needs improvement |
| Automated component data fetching | Implemented |
| PC component exploration and optimization | Not implemented |
| PC recommendation system | Not implemented |

### Performance graphs

Dataset coverage and held-out-hardware model comparisons are available in
[`results/README.md`](results/README.md).
The figures are generated from the adjacent CSV files with pandas and Matplotlib;
MAPE is lower-is-better and Spearman correlation is higher-is-better.

## 5. Next Steps

1. **Model generalization:** Improve prediction accuracy and reliability for unseen hardware.
2. **additional specification** fetch additional information via serpAPI or something else.
3. **improve compatibility veirifer** add new specification info and improve accuracy. 
4. **Exploration model:** Develop a search or evolutionary optimization algorithm to generate and evaluate compatible PC combinations.
5. **Recommendation system:** Recommend optimized PC configurations based on user preferences, budget, and predicted performance.

-> I will finish phase 1 to 3 or 4 this week. and connect them to entire pipeline.

API
・SearchAPI -> for collecting current PC-part listings and prices
・prediction model API(it will display score as output and it will require each components numerical and categorical data which isconverted in feature_category.py)

## progress demo
[Screencast from 2026-10-26 23-54-52.webm](https://github.com/user-attachments/assets/e7a20e79-9fe2-43c4-898c-ed4ce4ae9380)


### what changes
I tried to fetch dynamic data from idividual websites like ebay,, but it is no efficient and their API account is unstable(my aacount already become inactivate because of something?)

