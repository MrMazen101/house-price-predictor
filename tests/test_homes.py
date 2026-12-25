import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import complexity_curve, evaluate, fit_best_tree, load_homes, repeated_predictions  # noqa: E402


def test_model_beats_guessing_the_average():
    result = evaluate(*load_homes())
    assert result["r2"] > 0.7
    assert result["mean_error"] < result["baseline_error"] / 1.5


def test_better_home_costs_more():
    model = fit_best_tree(*load_homes())
    homes = pd.DataFrame({"RM": [5.0, 8.0], "LSTAT": [30.0, 4.0], "PTRATIO": [21.0, 13.0]})
    cheap, expensive = model.predict(homes)
    assert expensive > 2 * cheap


def test_deep_trees_overfit():
    curve = complexity_curve(*load_homes()).set_index("depth")
    assert curve.loc[10, "Training"] > curve.loc[4, "Training"]
    assert curve.loc[10, "Validation"] < curve.loc[4, "Validation"]


def test_repeated_predictions_are_plausible():
    features, prices = load_homes()
    predictions = repeated_predictions(features, prices, features.head(1), depth=4)
    assert len(predictions) == 10
    assert prices.min() <= min(predictions) <= max(predictions) <= prices.max()


def test_dashboard_updates_the_price():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    before = app.metric[0].value
    app.sidebar.slider[0].set_value(8.0).run()
    assert not app.exception
    assert app.metric[0].value != before
