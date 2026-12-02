"""Checks for Final evidence that the Midterm runners do not collect."""

import numpy as np

from experiments.run_final import run_label_drift, summarize_root
from mlhat.drift import DriftAction
from mlhat.leaves import MultiLabelLeafPredictor
from mlhat.tree import RootDriftObservation


def test_final_knn_uses_leaf_seed_when_enabled() -> None:
    assert MultiLabelLeafPredictor(8, seed=17, seed_knn=True)._low_model.engine.seed == 17
    assert MultiLabelLeafPredictor(8, seed=17)._low_model.engine.seed is None


def test_root_summary_keeps_pre_window_open_and_censors_decisions_after_end() -> None:
    def observation(
        sample: int, action: DriftAction = DriftAction.NONE, epsilon: float | None = None,
    ) -> RootDriftObservation:
        return RootDriftObservation(sample, 0, 600, 201, 0.3, 0.5, epsilon, action)

    trace = [
        observation(3, DriftAction.START_BACKGROUND),
        observation(5, DriftAction.DISCARD_BACKGROUND, 0.1),
        observation(9, DriftAction.START_BACKGROUND),
        observation(10, epsilon=0.1),
        observation(11, epsilon=0.09),
        observation(14, DriftAction.DISCARD_BACKGROUND, 0.08),
    ]
    lifetime, = summarize_root(trace, 11, 13)
    assert lifetime["opened_at"] == 9
    assert lifetime["first_comparison"]["sample_index"] == 10
    assert lifetime["decision"] is None


def test_label_drift_replays_frozen_predictions_and_dilutes_one_label() -> None:
    class FixedPredictor:
        def __init__(self) -> None:
            self.learned = []
            self.predicted = []

        def learn_one(self, features, labels) -> None:
            self.learned.append(int(features[0]))

        def predict_one(self, features) -> np.ndarray:
            self.predicted.append(int(features[0]))
            return np.zeros(8, dtype=np.int64)

    model = FixedPredictor()
    config = {
        "train_end": 4, "drift_start": 9, "stream_end": 12, "target_label_index": 0,
        "adwin_delta": 0.002, "signal_window": 2, "plot_window": 3,
    }
    features = np.arange(1, 13, dtype=np.float64).reshape(-1, 1)
    labels = np.zeros((12, 8), dtype=np.int64)
    result, rows = run_label_drift(model, features, labels, config)
    assert model.learned == list(range(1, 5))
    assert model.predicted == list(range(5, 13))
    assert not labels.any()
    assert result["summary"]["post_target_delta"] == 1.0
    assert result["summary"]["post_hamming_delta"] == 0.125
    assert result["summary"]["flip/target/missed"]
    assert result["summary"]["control/hamming/alarms_after_marker"] == 0
    assert [row["sample_index"] for row in rows] == [7, 10, 12]
