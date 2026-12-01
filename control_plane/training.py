"""Background (re)training from the API with hot-reload of the forecaster."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any

from control_plane.schemas import TrainStatus
from ml_engine.inference import TrafficForecaster

logger = logging.getLogger("control_plane.training")


class TrainingManager:
    def __init__(self, forecaster: TrafficForecaster) -> None:
        self.forecaster = forecaster
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status = TrainStatus(state="idle")

    def status(self) -> TrainStatus:
        with self._lock:
            return self._status.model_copy()

    def start(self, epochs: int, regenerate: bool = False) -> TrainStatus:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._status.model_copy()
            self._status = TrainStatus(
                state="running", epochs=epochs, message="training started",
                started_at=datetime.now(timezone.utc),
            )
            self._thread = threading.Thread(target=self._run, args=(epochs, regenerate), daemon=True, name="trainer")
            self._thread.start()
            return self._status.model_copy()

    def _progress(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self._status = self._status.model_copy(update={
                "epoch": rec["epoch"],
                "epochs": rec["epochs"],
                "last_val_loss": rec["val_loss"],
                "last_val_rps_mae": rec["val_rps_mae"],
                "best_epoch": rec["best_epoch"],
                "message": f"epoch {rec['epoch']}/{rec['epochs']} val RPS MAE {rec['val_rps_mae']:.2f}",
            })

    def _run(self, epochs: int, regenerate: bool) -> None:
        try:
            from ml_engine.train import train_model  # heavy import kept off the request path

            report = train_model(epochs=epochs, regenerate=regenerate, progress_callback=self._progress)
            loaded = self.forecaster.load()
            v = report.get("validation", {})
            with self._lock:
                self._status = self._status.model_copy(update={
                    "state": "completed" if loaded else "failed",
                    "finished_at": datetime.now(timezone.utc),
                    "message": (
                        f"best epoch {report['best_epoch']}: RPS MAE {v.get('rps_mae', 0):.2f}, "
                        f"RMSE {v.get('rps_rmse', 0):.2f}, P90 coverage {v.get('rps_p90_coverage_pct', 0):.1f}% "
                        "- model hot-reloaded" if loaded else "training finished but checkpoint failed to load"
                    ),
                })
        except Exception as exc:
            logger.exception("background training failed")
            with self._lock:
                self._status = self._status.model_copy(update={
                    "state": "failed", "finished_at": datetime.now(timezone.utc), "message": str(exc),
                })
