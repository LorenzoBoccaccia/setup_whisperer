# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Per-frame cProfile collector that splits captures into slow and normal frames.

cProfile shares Python's trace hook with yappi, so only one of the two may be
active in a thread at a time; ``main.py`` gates them through ``frame_profile_session``.
"""

from __future__ import annotations

import cProfile
import io
import logging
import pstats
import time
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Union

logger = logging.getLogger(__name__)


class FrameProfileSplit:
    def __init__(
        self,
        slow_threshold_ms: float = 25.0,
        max_per_class: int = 200,
        autosave_dir: Optional[Union[str, Path]] = None,
        autosave_every_n: int = 50,
        autosave_min_interval_s: float = 10.0,
    ) -> None:
        self._threshold_s = slow_threshold_ms / 1000.0
        self._max = max_per_class
        self._slow: List[cProfile.Profile] = []
        self._normal: List[cProfile.Profile] = []
        self._slow_elapsed_ms: List[float] = []
        self._normal_elapsed_ms: List[float] = []
        self._autosave_dir = Path(autosave_dir) if autosave_dir else None
        self._autosave_every_n = max(1, autosave_every_n)
        self._autosave_min_interval_s = autosave_min_interval_s
        self._captures_since_save = 0
        self._last_save_time = time.perf_counter()

    @contextmanager
    def capture(self):
        prof = cProfile.Profile()
        t0 = time.perf_counter()
        prof.enable()
        try:
            yield
        finally:
            prof.disable()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > self._threshold_s * 1000.0:
                self._append_capped(self._slow, prof, elapsed_ms, self._slow_elapsed_ms)
            else:
                self._append_capped(self._normal, prof, elapsed_ms, self._normal_elapsed_ms)
            self._maybe_autosave()

    def _maybe_autosave(self) -> None:
        if self._autosave_dir is None:
            return
        self._captures_since_save += 1
        if self._captures_since_save < self._autosave_every_n:
            return
        if (time.perf_counter() - self._last_save_time) < self._autosave_min_interval_s:
            return
        try:
            self.save(self._autosave_dir)
        except Exception as exc:
            logger.warning("frame profile autosave failed: %s", exc)
        self._captures_since_save = 0
        self._last_save_time = time.perf_counter()

    def _append_capped(
        self,
        profiles: List[cProfile.Profile],
        prof: cProfile.Profile,
        elapsed_ms: float,
        elapsed_list: List[float],
    ) -> None:
        profiles.append(prof)
        elapsed_list.append(elapsed_ms)
        if len(profiles) > self._max:
            profiles.pop(0)
            elapsed_list.pop(0)

    def save(self, out_dir: Union[str, Path]) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._write_class(out, "slow", self._slow, self._slow_elapsed_ms)
        self._write_class(out, "normal", self._normal, self._normal_elapsed_ms)

    @staticmethod
    def _write_class(
        out: Path,
        label: str,
        profiles: List[cProfile.Profile],
        elapsed_ms: List[float],
    ) -> None:
        if not profiles:
            logger.info("frame profile: no %s frames captured", label)
            return
        merged = pstats.Stats(*profiles)
        merged.dump_stats(str(out / f"frames_{label}.pstat"))

        buf = io.StringIO()
        merged_text = pstats.Stats(*profiles, stream=buf)
        merged_text.sort_stats("cumulative").print_stats(80)
        with open(out / f"frames_{label}_top.txt", "w", encoding="utf-8") as f:
            f.write(f"# frames captured: {len(profiles)}\n")
            if elapsed_ms:
                f.write(
                    f"# elapsed_ms: min={min(elapsed_ms):.1f} max={max(elapsed_ms):.1f} "
                    f"mean={sum(elapsed_ms) / len(elapsed_ms):.1f} count={len(elapsed_ms)}\n"
                )
            f.write(buf.getvalue())
        logger.info(
            "frame profile: wrote %d %s frames to %s/frames_%s_top.txt (min=%.1fms max=%.1fms mean=%.1fms)",
            len(profiles),
            label,
            out,
            label,
            min(elapsed_ms) if elapsed_ms else 0,
            max(elapsed_ms) if elapsed_ms else 0,
            (sum(elapsed_ms) / len(elapsed_ms)) if elapsed_ms else 0,
        )


@contextmanager
def frame_profile_session(
    out_dir: str,
    slow_threshold_ms: float = 25.0,
    max_per_class: int = 200,
):
    """Install a FrameProfileSplit on TrackingConnector for the lifetime of the block.

    The connector's _run loop wraps each ``update_state()`` call with the
    profiler's ``capture()`` context whenever the class attribute is set.
    """
    from game_monitor.connectors.tracking_connector import TrackingConnector

    profiler = FrameProfileSplit(
        slow_threshold_ms=slow_threshold_ms,
        max_per_class=max_per_class,
        autosave_dir=out_dir,
    )
    previous = TrackingConnector._frame_profiler
    TrackingConnector._frame_profiler = profiler
    logger.info(
        "frame_profile_session: started (slow_threshold_ms=%.1f, max_per_class=%d, out_dir=%s)",
        slow_threshold_ms,
        max_per_class,
        out_dir,
    )
    try:
        yield profiler
    finally:
        TrackingConnector._frame_profiler = previous
        try:
            profiler.save(out_dir)
        except Exception as exc:
            logger.error("Error saving frame profile data: %s", exc, exc_info=True)
