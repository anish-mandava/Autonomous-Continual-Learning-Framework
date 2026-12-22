import numpy as np
from collections import deque
from river.drift import ADWIN, PageHinkley

class DriftDetectionEngine:

    def __init__(
        self,
        reference_error=0.05,
        adwin_delta=0.002,
        ph_threshold=30,
        cusum_threshold=10,
        cusum_allowance=0.05,
        required_votes=2,
        voting_window=100,
        cooldown=200
    ):

        self.adwin_delta = adwin_delta
        self.ph_threshold = ph_threshold

        self.reference_error = reference_error
        self.cusum_threshold = cusum_threshold
        self.cusum_allowance = cusum_allowance

        self.required_votes = required_votes
        self.voting_window = voting_window
        self.cooldown = cooldown

        self.events = []
        self.recent_errors = deque(maxlen=100)

        self.last_alarm = -np.inf

        self._initialize_detectors()


    def _initialize_detectors(self):

        self.adwin = ADWIN(
            delta=self.adwin_delta
        )

        self.page_hinkley = PageHinkley(
            threshold=self.ph_threshold,
            mode="up"
        )

        self.cusum_statistic = 0

        self.recent_alarms = {}


    def update(self, error, time):

        error = float(error)

        self.recent_errors.append(error)

        # ADWIN
        self.adwin.update(error)

        if self.adwin.drift_detected:
            self.recent_alarms["ADWIN"] = time

        # Page-Hinkley
        self.page_hinkley.update(error)

        if self.page_hinkley.drift_detected:
            self.recent_alarms["Page-Hinkley"] = time

        # CUSUM
        self.cusum_statistic = max(
            0,
            self.cusum_statistic
            + error
            - self.reference_error
            - self.cusum_allowance
        )

        if self.cusum_statistic > self.cusum_threshold:

            self.recent_alarms["CUSUM"] = time

            self.cusum_statistic = 0

        # Retain only recent detector alarms
        active_detectors = [
            name
            for name, alarm_time in self.recent_alarms.items()
            if time - alarm_time <= self.voting_window
        ]

        drift_detected = (
            len(active_detectors) >= self.required_votes
            and time - self.last_alarm >= self.cooldown
        )

        event = None

        if drift_detected:

            event = {
                "time": int(time),
                "event": "DRIFT_DETECTED",
                "detectors": active_detectors.copy(),
                "votes": len(active_detectors),
                "recent_error_rate": float(
                    np.mean(self.recent_errors)
                )
            }

            self.events.append(event)

            self.last_alarm = time

            # Clear consumed alarms
            self.recent_alarms = {}

        return {
            "time": int(time),
            "drift_detected": drift_detected,
            "active_detectors": active_detectors,
            "votes": len(active_detectors),
            "event": event
        }


    def reset_after_adaptation(self, reference_error):

        self.reference_error = reference_error

        self.recent_errors.clear()

        self._initialize_detectors()