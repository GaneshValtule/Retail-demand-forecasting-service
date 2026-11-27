import json

import numpy as np

from retail_forecast.ml.tuning import load_tuned_params, tune


def test_tune_two_trials_writes_report(cfg, ds):
    assert load_tuned_params(cfg) is None
    res = tune(cfg, ds, n_trials=2, folds=2, num_boost_round=20)
    path = cfg.paths.reports / "tuning.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["n_trials"] == 2 and len(saved["trials"]) == 2
    assert saved["trials"][0]["params"]["num_leaves"] == cfg["model"]["params"]["num_leaves"]
    assert np.isfinite(res["default_wrmsse"]) and res["tuned_wrmsse"] <= res["default_wrmsse"]
    assert res["gain_pct"] >= 0
    assert len(res["origins"]) == 2 and res["origins"][-1] == ds.last_day - 28
    best = load_tuned_params(cfg)
    assert set(best) == {"params", "num_boost_round", "tweedie_variance_power"}
    assert {"num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction",
            "lambda_l2"} == set(best["params"])
    assert best["num_boost_round"] <= 20
    # seeded: same trials again
    again = tune(cfg, ds, n_trials=2, folds=2, num_boost_round=20, write=False)
    assert again["trials"][1]["params"] == res["trials"][1]["params"]
    assert again["tuned_wrmsse"] == res["tuned_wrmsse"]
