"""
Works through the messages waiting for the AI. The backend starts it by itself;
with WORKER_THREADS=0 it runs on its own, on as many computers as you like:
    python -m app.worker

The queue is in MongoDB: a PENDING message is a job, held with a lease that is
renewed while somebody works on it. If a worker dies, the lease runs out and
another worker takes the message.
"""
import logging
import os
import signal
import socket
import threading
import uuid
from datetime import timedelta

from app.clinic import doctor_queue_counts, fail_to_hitl, finish_interrupted_offers
from app.config import get_settings
from app.data import Message, MessageStatus, SystemStatus, WorkerView, utcnow
from app.functions import (
    NO_ID,
    _col,
    _shared,
    claim_next_message,
    current_clinic,
    list_clinics,
    set_lease,
    use_clinic,
)
from app.llm import run_workflow

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3   # a message that keeps stopping the server goes to a doctor
BEAT_SECONDS = 30  # well inside the lease of two minutes
ALIVE = timedelta(seconds=3 * BEAT_SECONDS)


class Worker:
    def __init__(self, threads: int):
        self.worker_id = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:4]}"
        self.threads = threads
        self._stop = threading.Event()
        self._busy: dict[str, str] = {}  # message_id -> clinic_id
        self._lock = threading.Lock()

    def start(self) -> None:
        # Daemons: a call to the model can take minutes and can't be cancelled.
        for i in range(self.threads):
            threading.Thread(target=self._work, args=(i,), daemon=True, name=f"ai-{i}").start()
        threading.Thread(target=self._keep_alive, daemon=True, name="ai-lease").start()

    def stop(self) -> None:
        """Give unfinished messages back, so the next start continues with them at once."""
        self._stop.set()
        for message_id, clinic_id in self._holding():
            with use_clinic(clinic_id):
                set_lease(message_id, held=False)
        _shared("workers").delete_one({"worker_id": self.worker_id})

    def _holding(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._busy.items())

    def _work(self, turn: int) -> None:
        while not self._stop.is_set():
            turn += 1
            try:
                found = self.work_once(turn)
            except Exception:  # e.g. MongoDB restarting: try again, never stop working
                logger.exception("the queue can't be read")
                found = False
            if not found:
                self._stop.wait(1)

    def work_once(self, turn: int = 0) -> bool:
        """One message, from the clinic whose turn it is. False if nothing is waiting."""
        clinics = list_clinics()
        start = turn % len(clinics)  # a busy clinic must not hold up the others
        for c in clinics[start:] + clinics[:start]:
            with use_clinic(c.clinic_id):
                message = claim_next_message()
                if message:
                    self._process(message)
                    return True
        return False

    def _process(self, message: Message) -> None:
        mid = message.message_id
        with self._lock:
            self._busy[mid] = current_clinic()
        try:
            if message.attempts > MAX_ATTEMPTS:
                fail_to_hitl(mid, f"The server stopped {MAX_ATTEMPTS} times while working on this message.")
            else:
                run_workflow(mid, message.patient_id, message.attempts)
        except Exception:
            logger.exception("message %s failed", mid)  # run_workflow gave it to a doctor
        finally:
            with self._lock:
                self._busy.pop(mid, None)
        logger.info("clinic=%s message=%s seconds=%.1f", current_clinic(), mid,
                    (utcnow() - message.started_at).total_seconds())

    def _keep_alive(self) -> None:
        while True:
            try:
                self.beat()
            except Exception:
                logger.exception("the worker can't report")
            if self._stop.wait(BEAT_SECONDS):
                return

    def beat(self) -> None:
        busy = self._holding()
        for message_id, clinic_id in busy:
            with use_clinic(clinic_id):
                set_lease(message_id, held=True)
        _shared("workers").update_one({"worker_id": self.worker_id}, {"$set": {
            "threads": self.threads, "busy": len(busy), "at": utcnow()}}, upsert=True)
        for c in list_clinics():
            with use_clinic(c.clinic_id):
                finish_interrupted_offers()


def live_workers() -> list[WorkerView]:
    return [WorkerView(**d) for d in _shared("workers").find({"at": {"$gt": utcnow() - ALIVE}}, NO_ID)]


def system_status() -> SystemStatus:
    """The numbers of the current clinic: the queue, and the last day's speed."""
    now, messages = utcnow(), _col("messages")
    waiting = list(messages.find({"status": MessageStatus.PENDING.value}, {"created_at": 1}))
    done = list(messages.find(
        {"created_at": {"$gt": now - timedelta(days=1)}, "status": {"$ne": MessageStatus.PENDING.value}},
        {"resolved_by": 1, "started_at": 1, "status_history": 1, "timings": 1}))
    seconds = [(d["status_history"][1]["at"] - d["started_at"]).total_seconds()
               for d in done if d.get("started_at") and len(d["status_history"]) > 1]
    steps: dict[str, list[float]] = {}
    for d in done:
        for name, took in (d.get("timings") or {}).items():
            steps.setdefault(name, []).append(took)
    with_doctors, overdue = doctor_queue_counts()
    return SystemStatus(
        waiting_for_ai=len(waiting),
        longest_wait_seconds=max(((now - d["created_at"]).total_seconds() for d in waiting), default=0),
        with_doctors=with_doctors, overdue=overdue, processed_today=len(done),
        answered_by_ai=sum(d.get("resolved_by") == "AUTO" for d in done),
        average_seconds=round(sum(seconds) / len(seconds), 1) if seconds else None,
        step_seconds={n: round(sum(t) / len(t), 1) for n, t in steps.items()}, workers=live_workers())


def set_up_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per model call


if __name__ == "__main__":
    set_up_logging()
    worker = Worker(get_settings().worker_threads or 2)
    done = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: done.set())
    worker.start()
    logger.info("Worker %s started with %d threads. Ctrl+C stops it.", worker.worker_id, worker.threads)
    while not done.wait(1):  # a wait without a time limit ignores Ctrl+C on Windows
        pass
    worker.stop()
