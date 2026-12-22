"""Archived-model recurrence handling for PhoenixML Notebook 5."""
import copy
from time import perf_counter
import numpy as np
from .adaptation import SelfHealingML
from .continual import ContinualMLP, predict_model


class ArchiveSelfHealingML(SelfHealingML):
    """Try an archived, previously deployed model before retraining.

    A selection window ranks fixed archived models. A disjoint validation
    window tests only the selected candidate vs. the current champion.
    The original post-promotion guard also applies to reused models.
    """
    def __init__(self, X_initial, y_initial, archive_enabled=True,
                 archive_screen_count=40, archive_validation_count=60,
                 archive_size=5, **kwargs):
        if min(archive_screen_count, archive_validation_count, archive_size) < 1:
            raise ValueError("Archive sizes and windows must be positive")
        super().__init__(X_initial, y_initial, **kwargs)
        self.archive_enabled = bool(archive_enabled)
        self.archive_screen_count = int(archive_screen_count)
        self.archive_validation_count = int(archive_validation_count)
        self.archive_size = int(archive_size)
        self.archive_anchors = {0: (self.anchor_X.copy(), self.anchor_y.copy())}
        self.archive_eligible = {0}
        self.archive_models = {}
        self.archive_choice = None
        self.archive_scores = {}
        self.archive_reuse_count = 0

    def _remember_guard_pass(self):
        # Only guard-passed models become eligible, plus the original v0.
        self.archive_anchors[self.version] = (
            self.anchor_X.copy(), self.anchor_y.copy())
        self.archive_eligible.add(self.version)

    def _finish_guard(self, t):
        failed_version = self.version
        super()._finish_guard(t)
        if self.version != failed_version:
            self.archive_eligible.discard(failed_version)
            self.archive_anchors.pop(failed_version, None)
        else:
            self._remember_guard_pass()

    def _start_candidate(self, t, reason):
        eligible = sorted(self.archive_eligible - {self.version})
        # Retain original model when possible; rank remaining by version recency.
        selected = eligible[-self.archive_size:]
        if 0 in eligible and 0 not in selected:
            selected = [0] + selected[1:]
        if not self.archive_enabled or not selected:
            return super()._start_candidate(t, reason)
        self.archive_models = {}
        for version in selected:
            # Copying champion avoids changing global RNG during model construction.
            model = copy.deepcopy(self.champion)
            model.load_state_dict(self.registry[version])
            self.archive_models[version] = model
        self.archive_scores = {version: [] for version in selected}
        self.archive_champion_scores = []
        self.archive_choice = None
        self.phase = "archive_screening"
        self.log(t, "DRIFT_DETECTED", reason=reason,
                 recent_error=float(np.mean(self.recent_errors)))
        self.log(t, "ARCHIVE_SCREEN_STARTED", archive_candidates=selected,
                 screening_samples=self.archive_screen_count)

    def _fallback(self, t, reason):
        self.log(t, "ARCHIVE_FALLBACK", reason=reason)
        self.archive_models.clear()
        self.archive_choice = None
        # Reuse the original training workflow without issuing a duplicate drift alarm.
        self.phase = "collecting"
        self.train_X, self.train_y = [], []
        self.replay_snapshot = (self.memory.sample(self.replay_count)
                                if self.strategy == "replay" else None)

    def _screen_decision(self, t):
        # Tie-break on newest version (deterministic).
        winner = max(self.archive_scores,
                     key=lambda v: (np.mean(self.archive_scores[v]), v))
        old = float(np.mean(self.archive_champion_scores))
        new = float(np.mean(self.archive_scores[winner]))
        self.log(t, "ARCHIVE_SCREEN_COMPLETED", candidate_version=winner,
                 champion_accuracy=old, challenger_accuracy=new, gain=new-old,
                 screening_samples=len(self.archive_champion_scores))
        if new <= old or new-old < self.min_gain:
            self._fallback(t, "no_archive_improved_screening")
            return
        self.archive_choice = winner
        self.archive_models = {winner: self.archive_models[winner]}
        self.archive_champion_scores = []
        self.archive_validation_scores = []
        self.phase = "archive_validating"

    def _archive_decision(self, t):
        old = float(np.mean(self.archive_champion_scores))
        new = float(np.mean(self.archive_validation_scores))
        version = self.archive_choice
        gain = new-old
        if gain > 0 and gain >= self.min_gain:
            self.previous = self.champion
            self.previous_version = self.version
            self.previous_anchor = (self.anchor_X, self.anchor_y)
            self.champion = self.archive_models[version]
            self.version = version  # redeploy exact archived identity, not a new version
            self.anchor_X, self.anchor_y = (
                a.copy() for a in self.archive_anchors[version])
            self.guard_current, self.guard_previous = [], []
            self.phase = "guard"
            self.reference_error = 1-new
            self.archive_reuse_count += 1
            self.log(t, "ARCHIVE_MODEL_REUSED", previous_version=self.previous_version,
                     restored_version=version, champion_accuracy=old,
                     challenger_accuracy=new, gain=gain,
                     validation_samples=len(self.archive_validation_scores))
            self.archive_models.clear()
            self.archive_choice = None
        else:
            self.log(t, "ARCHIVE_REJECTED", candidate_version=version,
                     champion_accuracy=old, challenger_accuracy=new, gain=gain,
                     validation_samples=len(self.archive_validation_scores))
            self._fallback(t, "archive_failed_fresh_validation")

    def step(self, x, y, t):
        if self.phase not in {"archive_screening", "archive_validating"}:
            return super().step(x, y, t)
        # Mirror the parent's prequential logging contract. Only the current
        # label enters selection/validation after predictions have been made.
        if self.last_time is not None and t <= self.last_time:
            raise ValueError("Stream times must increase strictly")
        self.last_time = t
        x = np.asarray(x, dtype=np.float32)
        X_one, y = x.reshape(1, -1), int(y)
        served_version, served_phase = self.version, self.phase
        pred = int(predict_model(self.champion, X_one)[0])
        baseline_pred = int(predict_model(self.baseline, X_one)[0])
        correct = int(pred == y)
        shadow_pred = None
        if self.phase == "archive_screening":
            self.archive_champion_scores.append(correct)
            for version, model in self.archive_models.items():
                p = int(predict_model(model, X_one)[0])
                self.archive_scores[version].append(int(p == y))
            if len(self.archive_champion_scores) == self.archive_screen_count:
                self._screen_decision(t)
        else:
            shadow_pred = int(predict_model(self.archive_models[self.archive_choice], X_one)[0])
            self.archive_champion_scores.append(correct)
            self.archive_validation_scores.append(int(shadow_pred == y))
            if len(self.archive_validation_scores) == self.archive_validation_count:
                self._archive_decision(t)
        # This record is about the actual model that served BEFORE a deployment.
        self.memory.add(x, y)
        record = dict(time=int(t), actual=y, prediction=pred,
                      baseline_prediction=baseline_pred, correct=correct,
                      baseline_correct=int(baseline_pred == y),
                      model_version=served_version, phase=served_phase,
                      next_phase=self.phase, detector_votes=0,
                      shadow_prediction=shadow_pred)
        self.records.append(record)
        return record

    def finish(self):
        if self.phase in {"archive_screening", "archive_validating"}:
            if not self.events or self.events[-1]["event"] != "STREAM_ENDED_PENDING":
                self.log(self.last_time, "STREAM_ENDED_PENDING", pending_phase=self.phase)
        return super().finish()
