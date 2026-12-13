import joblib
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models_da3", "model.joblib")
FEATURE_PATH = os.path.join(BASE_DIR, "models_da3", "feature_columns.json")

model = joblib.load(MODEL_PATH)
FEATURE_COLS = json.loads(open(FEATURE_PATH, encoding='utf-8').read())

def predict():
    # Tạm thời trả về dữ liệu mẫu để test (vì logic build features phức tạp)
    # Trong thực tế, bạn cần copy file observations.parquet và logic build_feature_frame từ dự án 3 sang
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "horizon": 1,
        "points": [
            {"station": "Aotizhongxin", "source_datetime": "2026-12-13T00:00:00", "predicted_pm25": 20.5, "horizon": 1},
            {"station": "Changping", "source_datetime": "2026-12-13T00:00:00", "predicted_pm25": 18.2, "horizon": 1}
        ]
    }