import json

import pandas as pd
import httpx

from app.config import DATA_PATH, FEATURE_COLUMNS

if not DATA_PATH.exists():
    raise SystemExit(f"Dataset not found: {DATA_PATH}")

row = pd.read_csv(DATA_PATH, nrows=1)[FEATURE_COLUMNS].iloc[0].to_dict()
response = httpx.post("http://127.0.0.1:8000/predict", json=row, timeout=60)
print(f"HTTP {response.status_code}")
print(json.dumps(response.json(), indent=2))
