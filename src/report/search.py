from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


def make_search_report(search: GridSearchCV | RandomizedSearchCV) -> pd.DataFrame:
    results = pd.DataFrame(search.cv_results_)
    keep_columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
        "mean_score_time",
        "params",
    ]
    report = results[keep_columns].copy()
    report["params"] = report["params"].apply(lambda value: json.dumps(value, sort_keys=True))
    return report.sort_values(["rank_test_score", "mean_test_score"], ascending=[True, False])
