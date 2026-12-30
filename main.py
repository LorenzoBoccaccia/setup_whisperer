# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import argparse
import atexit
import contextlib
import faulthandler
import logging
import logging.handlers
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import yappi
import pygame

from game_monitor.connectors.assetto_corsa.csp_app_installer import install_csp_app
from game_monitor.game_thread import GameThread
from storage.database import DatabaseManager
from storage.lap_recordings import LapRecordings
from utils.constants import USER_TERMINATED_LOG_MARKER
from utils.gc_tuning import tune_gc_for_realtime
from utils.logging_config import DuplicateCollapsingHandler
from utils.voice_manager import choose_voice_key
from voice.voice_client import VoiceModuleClient

logger = logging.getLogger(__name__)

# Where lap recordings are written, under the directory the app runs from.
RECORDINGS_DIRECTORY = Path("recordings")


def configure_logging() -> logging.handlers.QueueListener:
    """Attach a non-blocking root-logger pipeline.

    Records are queued and written off the hot path; each sink collapses repeated
    lines. ``messages.log`` is appended to so a crash-and-restart keeps its history.
    """
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('messages.log', mode="a", encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO)

    sinks = [DuplicateCollapsingHandler(target) for target in (file_handler, stream_handler)]

    log_queue: "queue.Queue[logging.LogRecord]" = queue.Queue(-1)
    queue_handler = logging.handlers.QueueHandler(log_queue)
    listener = logging.handlers.QueueListener(
        log_queue, *sinks, respect_handler_level=True
    )
    listener.start()
    # Stop the listener cleanly at interpreter shutdown so buffered records
    # are flushed before the process exits.
    atexit.register(listener.stop)

    logger_root = logging.getLogger()
    logger_root.setLevel(logging.INFO)
    logger_root.addHandler(queue_handler)
    return listener


def install_native_crash_trace() -> None:
    """Write every thread's Python stack to ``crash.log`` when the process dies in native code.

    The file stays open in append mode for the process's life, as the fault handler
    writes to it from a dying process.
    """
    crash_log = open("crash.log", "a", encoding="utf-8")
    crash_log.write(f"--- setup_whisperer pid {os.getpid()} started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    crash_log.flush()
    faulthandler.enable(file=crash_log, all_threads=True)


def install_fail_fast(log_listener: logging.handlers.QueueListener) -> None:
    """Crash the whole process when any thread dies on an unhandled exception.

    The hook drains the logging queue (``os._exit`` skips ``atexit``) and kills
    the process so a dead data thread never leaves the UI on frozen state.
    """
    def _fail_fast(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        logger.critical(
            "Thread %r died — crashing the app (fail-fast policy)",
            args.thread.name if args.thread else "<unknown>",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        log_listener.stop()
        os._exit(1)

    threading.excepthook = _fail_fast


def save_yappi_profile(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    func_stats = yappi.get_func_stats()
    func_stats.save(str(out / "yappi.pstat"), type="pstat")
    func_stats.save(str(out / "yappi.callgrind"), type="callgrind")

    with open(out / "yappi_top.txt", "w", encoding="utf-8") as f:
        func_stats.sort("tsub", "desc").print_all(
            out=f,
            columns={
                0: ("name", 80),
                1: ("ncall", 10),
                2: ("tsub", 10),
                3: ("ttot", 10),
                4: ("tavg", 10),
            },
        )

    with open(out / "yappi_threads.txt", "w", encoding="utf-8") as f:
        yappi.get_thread_stats().print_all(out=f)

    logger.info(f"yappi profile written to {out}/")


@contextlib.contextmanager
def profiling_session(out_dir: str):
    yappi.set_clock_type("WALL")
    yappi.set_context_backend("native_thread")
    try:
        with yappi.run(builtins=True, profile_threads=True):
            yield
    finally:
        try:
            save_yappi_profile(out_dir)
        except Exception as exc:
            logger.error(f"Error saving profiling data: {exc}", exc_info=True)


class Shutdown:
    def __init__(self) -> None:
        self._steps: list[tuple[str, Callable[[], None]]] = []

    def register(self, label: str, fn: Callable[[], None]) -> None:
        self._steps.append((label, fn))

    def run(self) -> None:
        for label, fn in reversed(self._steps):
            try:
                fn()
            except Exception as exc:
                logger.error(f"Error during {label}: {exc}", exc_info=True)


class StopSignal:
    """The stop signal this process received, if any: Ctrl-C, Ctrl-Break, or one a supervisor sends.

    The handler only records it. It runs between whatever bytecodes the main
    thread was executing, so the logging and the teardown belong to the main
    loop that notices it.
    """

    SIGNALS = (signal.SIGINT, signal.SIGBREAK, signal.SIGTERM)

    def __init__(self) -> None:
        self._received: Optional[signal.Signals] = None
        for stop in self.SIGNALS:
            signal.signal(stop, self._record)

    def _record(self, signum: int, frame) -> None:
        self._received = signal.Signals(signum)

    @property
    def received(self) -> Optional[signal.Signals]:
        return self._received


def parse_arguments(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time sim-racing race engineer.")
    parser.add_argument(
        "--record",
        action="store_true",
        help=f"keep every lap the player completes under {RECORDINGS_DIRECTORY}/, not only the last and fastest",
    )
    return parser.parse_args(argv)


def run_app(record_laps: bool) -> None:
    db_manager = DatabaseManager.get_instance()
    voice_client = VoiceModuleClient()
    logger.info("Starting voice client")
    voice_client.start(choose_voice_key(db_manager, voice_client.get_available_voices()))

    install_csp_app()

    shutdown = Shutdown()
    lap_recordings = LapRecordings(RECORDINGS_DIRECTORY, keep_every_lap=record_laps)
    logger.info(
        "Recording the last and fastest lap of every set of conditions%s under %s",
        ", and every completed lap," if record_laps else "",
        RECORDINGS_DIRECTORY.resolve(),
    )
    # Registered first, so it runs last: once the game thread has stopped handing laps over.
    shutdown.register("lap recordings stop", lap_recordings.stop)

    game_thread = GameThread(
        voice_client=voice_client,
        db_manager=db_manager,
        lap_recordings=lap_recordings,
    )

    shutdown.register("pygame quit", pygame.quit)
    shutdown.register("voice client shutdown", voice_client.shutdown)
    shutdown.register("game thread stop", game_thread.stop)

    # The permanent heap (voice model, database, connectors) is allocated by
    # now and no realtime thread has started, so this is the point where the
    # startup heap can be frozen out of every later collection.
    tune_gc_for_realtime()

    stop_signal = StopSignal()
    try:
        game_thread.start()
        # Poll instead of join() so a stop signal is noticed while the game runs.
        while game_thread.is_alive() and stop_signal.received is None:
            time.sleep(0.1)
        if stop_signal.received is not None:
            logger.info("%s - %s", USER_TERMINATED_LOG_MARKER, stop_signal.received.name)
    except Exception:
        logger.exception("Unexpected error in main loop")
    finally:
        logger.info("Final cleanup...")
        shutdown.run()


def main():
    arguments = parse_arguments()
    log_listener = configure_logging()
    install_fail_fast(log_listener)
    install_native_crash_trace()
    out_dir = os.getenv("SETUP_WHISPERER_PROFILE_DIR", "profile_out")
    # cProfile and yappi share the Python trace hook — pick one per run.
    # SETUP_WHISPERER_FRAME_PROFILE=1 enables the slow-vs-normal per-tick split
    # (utils.frame_profiler); otherwise the global yappi pass runs.
    if os.getenv("SETUP_WHISPERER_FRAME_PROFILE"):
        from utils.frame_profiler import frame_profile_session
        slow_threshold_ms = float(os.getenv("SETUP_WHISPERER_FRAME_PROFILE_THRESHOLD_MS", "25"))
        max_per_class = int(os.getenv("SETUP_WHISPERER_FRAME_PROFILE_MAX_PER_CLASS", "200"))
        with frame_profile_session(out_dir, slow_threshold_ms=slow_threshold_ms, max_per_class=max_per_class):
            run_app(arguments.record)
    else:
        with profiling_session(out_dir):
            run_app(arguments.record)


if __name__ == "__main__":
    main()
