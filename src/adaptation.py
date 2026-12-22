import copy
from collections import deque
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import optim

from .drift import DriftDetectionEngine
from .continual import ContinualMLP, ReplayBuffer, EWC, train_model, predict_model


class SelfHealingML:
    def __init__(self, X_initial, y_initial, strategy="replay", warmup_size=200,
                 train_count=160, validation_count=160, guard_count=120,
                 min_gain=0.03, rollback_margin=0.05, cooldown=200,
                 health_window=100, health_margin=0.15, memory_size=500,
                 replay_count=40, ewc_lambda=10.0, initial_epochs=50,
                 adaptation_epochs=15, learning_rate=0.005, seed=42):
        if strategy not in {"naive", "replay", "ewc"}:
            raise ValueError("Invalid adaptation strategy")
        if min(warmup_size, train_count, validation_count, guard_count,
               health_window, memory_size, replay_count, initial_epochs,
               adaptation_epochs) < 1:
            raise ValueError("Window, memory and epoch sizes must be positive")
        if cooldown < 0 or not 0 <= min_gain <= 1 or not 0 <= rollback_margin <= 1:
            raise ValueError("Invalid decision thresholds")
        torch.manual_seed(seed)
        self.strategy = strategy
        self.warmup_size = warmup_size
        self.train_count = train_count
        self.validation_count = validation_count
        self.guard_count = guard_count
        self.min_gain = min_gain
        self.rollback_margin = rollback_margin
        self.cooldown = cooldown
        self.health_margin = health_margin
        self.replay_count = replay_count
        self.ewc_lambda = ewc_lambda
        self.adaptation_epochs = adaptation_epochs
        self.learning_rate = learning_rate

        self.champion = ContinualMLP(input_dim=X_initial.shape[1])
        opt = optim.Adam(self.champion.parameters(), lr=learning_rate)
        start = perf_counter()
        train_model(self.champion, X_initial, y_initial, opt, epochs=initial_epochs)
        self.initial_training_seconds = perf_counter() - start
        self.baseline = copy.deepcopy(self.champion)
        self.anchor_X = np.array(X_initial, dtype=np.float32).copy()
        self.anchor_y = np.array(y_initial, dtype=np.float32).copy()
        self.memory = ReplayBuffer(capacity=memory_size, seed=seed)
        self.memory.add_batch(X_initial, y_initial)
        self.recent_errors = deque(maxlen=health_window)
        self.warmup_errors = []
        self.reference_error = None
        self.detector = None
        self.phase = "warmup"
        self.cooldown_remaining = 0
        self.version = 0
        self.next_version = 1
        self.registry = {0: copy.deepcopy(self.champion.state_dict())}
        self.events = []
        self.records = []
        self.last_time = None
        self.challenger = None
        self.previous = None

    def log(self, t, event, **details):
        self.events.append({"time": int(t), "event": event,
                            "active_version": self.version, **details})

    def _arm(self, reference_error, use_cooldown=True):
        # Only called with errors from already observed labels.
        self.reference_error = float(reference_error)
        self.detector = DriftDetectionEngine(reference_error=self.reference_error,
                                              required_votes=2, voting_window=100,
                                              cooldown=self.cooldown)
        self.recent_errors.clear()
        self.cooldown_remaining = self.cooldown if use_cooldown else 0
        self.phase = "monitoring"

    def _start_candidate(self, t, reason):
        self.phase = "collecting"
        self.train_X, self.train_y = [], []
        self.replay_snapshot = self.memory.sample(self.replay_count) if self.strategy == "replay" else None
        self.log(t, "DRIFT_DETECTED", reason=reason,
                 recent_error=float(np.mean(self.recent_errors)))

    def _fit_candidate(self, t):
        self.challenger = copy.deepcopy(self.champion)
        X = np.asarray(self.train_X, dtype=np.float32)
        y = np.asarray(self.train_y, dtype=np.float32)
        self.candidate_X, self.candidate_y = X.copy(), y.copy()
        opt = optim.Adam(self.challenger.parameters(), lr=self.learning_rate)
        start = perf_counter()
        regularizer = None
        if self.strategy == "replay":
            Xm, ym = self.replay_snapshot
            X, y = np.concatenate([X, Xm]), np.concatenate([y, ym])
        elif self.strategy == "ewc":
            regularizer = EWC(self.challenger, self.anchor_X, self.anchor_y,
                              importance=self.ewc_lambda)
        loss = train_model(self.challenger, X, y, opt, epochs=self.adaptation_epochs,
                           ewc=regularizer)
        self.champion_scores, self.challenger_scores = [], []
        self.phase = "validating"
        self.log(t, "CHALLENGER_TRAINED", strategy=self.strategy, training_loss=loss,
                 training_seconds=perf_counter()-start, training_samples=len(X))

    def _decide(self, t):
        old_acc = float(np.mean(self.champion_scores))
        new_acc = float(np.mean(self.challenger_scores))
        gain = new_acc - old_acc
        if gain >= self.min_gain and gain > 0:
            self.previous = self.champion
            self.previous_version = self.version
            self.previous_anchor = (self.anchor_X, self.anchor_y)
            self.champion = self.challenger
            self.anchor_X, self.anchor_y = self.candidate_X, self.candidate_y
            self.version = self.next_version
            self.next_version += 1
            self.registry[self.version] = copy.deepcopy(self.champion.state_dict())
            self.guard_current, self.guard_previous = [], []
            self.phase = "guard"
            self.reference_error = 1-new_acc
            self.log(t, "MODEL_PROMOTED", previous_version=self.previous_version,
                     champion_accuracy=old_acc, challenger_accuracy=new_acc, gain=gain,
                     validation_samples=len(self.champion_scores))
        else:
            self.log(t, "CHALLENGER_REJECTED", champion_accuracy=old_acc,
                     challenger_accuracy=new_acc, gain=gain,
                     validation_samples=len(self.champion_scores))
            # Do not normalize persistent degradation by replacing the healthy reference.
            self._arm(self.reference_error)
        self.challenger = None

    def _finish_guard(self, t):
        current_acc = float(np.mean(self.guard_current))
        previous_acc = float(np.mean(self.guard_previous))
        if previous_acc-current_acc >= self.rollback_margin and previous_acc > current_acc:
            failed_version = self.version
            self.champion = self.previous
            self.version = self.previous_version
            self.anchor_X, self.anchor_y = self.previous_anchor
            self.log(t, "MODEL_ROLLBACK", failed_version=failed_version,
                     restored_version=self.version, current_accuracy=current_acc,
                     previous_accuracy=previous_acc)
            # The previous champion's earlier healthy reference is not necessarily
            # valid now; use its fresh guard performance.
            self._arm(1-previous_acc)
        else:
            self.log(t, "GUARD_PASSED", current_accuracy=current_acc,
                     previous_accuracy=previous_acc)
            # Preserve the validation reference so later degradation remains visible.
            self._arm(self.reference_error)
        self.previous = None

    def step(self, x, y, t):
        """Serve a prediction before using the current label, then update the state."""
        if self.last_time is not None and t <= self.last_time:
            raise ValueError("Stream times must increase strictly")
        self.last_time = t
        x = np.asarray(x, dtype=np.float32)
        X_one = x.reshape(1, -1)
        y = int(y)
        served_version, served_phase = self.version, self.phase
        pred = int(predict_model(self.champion, X_one)[0])
        baseline_pred = int(predict_model(self.baseline, X_one)[0])
        correct = int(pred == y)
        error = 1-correct
        votes = 0
        shadow_pred = None

        if self.phase == "warmup":
            self.warmup_errors.append(error)
            if len(self.warmup_errors) == self.warmup_size:
                self._arm(np.mean(self.warmup_errors), use_cooldown=False)
                self.log(t, "MONITORING_STARTED", reference_error=self.reference_error)

        elif self.phase == "monitoring":
            self.recent_errors.append(error)
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
            else:
                status = self.detector.update(error, t)
                votes = status["votes"]
                degraded = (len(self.recent_errors) == self.recent_errors.maxlen
                            and np.mean(self.recent_errors) > self.reference_error+self.health_margin)
                if status["drift_detected"] or degraded:
                    reason = ("+".join(status["active_detectors"])
                              if status["drift_detected"] else "rolling_error_guard")
                    self._start_candidate(t, reason)

        elif self.phase == "collecting":
            self.train_X.append(x.copy())
            self.train_y.append(y)
            if len(self.train_y) == self.train_count:
                self._fit_candidate(t)

        elif self.phase == "validating":
            shadow_pred = int(predict_model(self.challenger, X_one)[0])
            self.champion_scores.append(correct)
            self.challenger_scores.append(int(shadow_pred == y))
            if len(self.champion_scores) == self.validation_count:
                self._decide(t)

        elif self.phase == "guard":
            shadow_pred = int(predict_model(self.previous, X_one)[0])
            self.guard_current.append(correct)
            self.guard_previous.append(int(shadow_pred == y))
            if len(self.guard_current) == self.guard_count:
                self._finish_guard(t)

        # Store current labeled observation only after predicting and updating.
        self.memory.add(x, y)
        record = {"time": int(t), "actual": y, "prediction": pred,
                  "baseline_prediction": baseline_pred, "correct": correct,
                  "baseline_correct": int(baseline_pred == y), "model_version": served_version,
                  "phase": served_phase, "next_phase": self.phase,
                  "detector_votes": votes, "shadow_prediction": shadow_pred}
        self.records.append(record)
        return record

    def finish(self):
        """Return logs; unfinished candidates are never promoted without validation."""
        if self.phase in {"collecting", "validating", "guard"}:
            if not self.events or self.events[-1]["event"] != "STREAM_ENDED_PENDING":
                self.log(self.last_time, "STREAM_ENDED_PENDING", pending_phase=self.phase)
        events = pd.DataFrame(self.events)
        if events.empty:
            events = pd.DataFrame(columns=["time", "event", "active_version"])
        return pd.DataFrame(self.records), events


def run_simulation(df, train_size=500, **config):
    required = {"time", "x1", "x2", "target"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required-set(df.columns)}")
    if not df.time.is_monotonic_increasing or not df.time.is_unique:
        raise ValueError("Data must be in chronological order without duplicate times")
    if not 0 < train_size < len(df):
        raise ValueError("Invalid initial training size")
    if not set(df.target.unique()).issubset({0, 1}):
        raise ValueError("Targets must be binary")
    X = df[["x1", "x2"]].to_numpy(dtype=np.float32)
    y = df.target.to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite input features")
    times = df.time.to_numpy()
    engine = SelfHealingML(X[:train_size], y[:train_size], **config)
    for i in range(train_size, len(df)):
        engine.step(X[i], y[i], times[i])
    results, events = engine.finish()
    return engine, results, events
