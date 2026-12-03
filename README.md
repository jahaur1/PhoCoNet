# PhoCoNet

## Run

CUDA is required.

```powershell
python -m pip install -r requirements.txt
python -B scripts/prepare_data.py --source PATH
python -B -m experiments.run_suite --run-id phoconet_20261027 --execute
```

Results are written to `result/<run-id>/`.

The evaluation code is [TFB](https://github.com/decisionintelligence/TFB) (`ts_benchmark`). PhoCoNet runs through its rolling-forecast pipeline.
