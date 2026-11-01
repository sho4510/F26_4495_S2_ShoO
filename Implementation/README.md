# PC Performance Prediction Model – Current Progress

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

## 3. Current Limitations and Unresolved Issues

### 3.1 Combining Component Performance Scores

**Problem:** How should the system combine individual component predictions into an overall PC performance score?

The current implementation calculates a workload-specific normalized recommendation index using a fixed reference of 100 and explicit profile weights. It is not measured universal whole-PC performance.

**Questions to investigate:**

- Should CPU, GPU, RAM, and storage scores be normalized?
- Should different components have different weights based on intended PC usage?
- Is it better to keep the scores separate rather than calculate a single overall score?

### 3.2 Prediction Accuracy for Unknown Components

**Problem:** Prediction accuracy is sometimes unstable for previously unseen PC components.

The models may perform well on familiar hardware but produce larger errors when predicting hardware specifications that differ significantly from the training data.

**Possible improvements:**

- Expand the training datasets to include more hardware architectures and generations.
- Improve feature engineering and hardware specification representation.
- Evaluate generalization using completely unseen hardware families.
- Investigate methods for estimating prediction uncertainty.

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
| CatBoost architecture adoption | Completed |
| CPU, GPU, RAM, SSD, and HDD prediction coverage | Implemented |
| Unified PC performance scoring | Implemented as an experimental workload-specific index |
| Improved prediction for unseen hardware | Needs improvement |
| Automated component data fetching | Partial: SerpAPI product search and local specification matching |
| PC component exploration and optimization | Not implemented |
| PC recommendation system | Not implemented |

### Performance graphs

Dataset coverage and held-out-hardware model comparisons are available in
[`results/README.md`](results/README.md).
The figures are generated from the adjacent CSV files with pandas and Matplotlib;
MAPE is lower-is-better and Spearman correlation is higher-is-better.

## 5. Next Steps

1. **Performance score integration:** Develop a method to normalize and combine benchmark predictions based on usage requirements.
2. **Model generalization:** Improve prediction accuracy and reliability for unseen hardware.
3. **Component data fetching:** Implement automated retrieval of available PC components, specifications, and prices.
4. **Exploration model:** Develop a search or evolutionary optimization algorithm to generate and evaluate compatible PC combinations.
5. **Recommendation system:** Recommend optimized PC configurations based on user preferences, budget, and predicted performance.

API
・SerpAPI -> for scraping pc parts data(scraping can allow system to get dynamic latest data)
・prediction model API(it will display score as output and it will require each components numerical and categorical data which isconverted in feature_category.py)

## progress demo
[Screencast from 2026-10-26 23-54-52.webm](https://github.com/user-attachments/assets/e7a20e79-9fe2-43c4-898c-ed4ce4ae9380)


### what changes
I tried to fetch dynamic data from idividual websites like ebay,, but it is no efficient and their API account is unstable(my aacount already become inactivate because of something?)

