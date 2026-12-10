# Model runtime

This directory prepares inputs and runs saved model weights. It is called by
the prediction and candidate workflows; it is not an HTTP API itself.

- `model_inference.py` loads CatBoost models and their encoders, produces
  benchmark predictions, and reads reference and uncertainty artifacts.
- `catboost_cli.py` is an offline CSV prediction command for a CatBoost task.
- `transformer_cli.py` is an offline research command for retained Transformer
  comparison weights; the deployed API does not use Transformer inference.

The FastAPI service is in `../api/prediction_model_api.py`; the workload
scoring functions are in `../scorer/component_scoring.py`. See the
[model guide](../model/README.md) for weight-file contents and evaluation
limitations. Experimental intervals are not a guarantee for a particular PC.
