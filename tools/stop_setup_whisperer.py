# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stop a running setup_whisperer cleanly, as Ctrl-Break in its own console would.

Attaches to each setup_whisperer's console and raises Ctrl-Break there; every process
on that console receives it, this one included.

    python tools/stop_setup_whisperer.py
"""

import ctypes
import sys
import threading
from pathlib import Path
from typing import List

import psutil

CTRL_BREAK_EVENT = 1
ATTACH_PARENT_PROCESS = -1
MAIN_SCRIPT = Path(__file__).resolve().parents[1] / "main.py"
DELIVERY_TIMEOUT_S = 5.0
EXIT_TIMEOUT_S = 30.0

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
HandlerRoutine = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)


class _CtrlBreakReceipt:
    """Native Ctrl-Break handler that confirms the event reached the console."""

    def __init__(self) -> None:
        self._received = threading.Event()
        self.handler = HandlerRoutine(self._on_event)

    def _on_event(self, event: int) -> bool:
        if event != CTRL_BREAK_EVENT:
            return False
        self._received.set()
        return True

    def expect(self) -> None:
        self._received.clear()

    def wait(self) -> None:
        if not self._received.wait(DELIVERY_TIMEOUT_S):
            raise TimeoutError(f"Ctrl-Break did not reach the console within {DELIVERY_TIMEOUT_S:.0f} s")


_receipt = _CtrlBreakReceipt()


def running_setup_whisperers() -> List[psutil.Process]:
    """Every process running this checkout's main.py."""
    found = []
    for process in psutil.process_iter(["cmdline", "cwd"]):
        arguments = process.info["cmdline"] or []
        cwd = process.info["cwd"]
        if cwd and any((Path(cwd) / argument).resolve() == MAIN_SCRIPT for argument in arguments[1:2]):
            found.append(process)
    return found


def send_ctrl_break(pid: int) -> None:
    """Raise Ctrl-Break on the console of this process id, and see it arrive."""
    kernel32.FreeConsole()
    try:
        if not kernel32.AttachConsole(pid):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel32.SetConsoleCtrlHandler(_receipt.handler, True):
            raise ctypes.WinError(ctypes.get_last_error())
        _receipt.expect()
        if not kernel32.GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        _receipt.wait()
    finally:
        kernel32.FreeConsole()
        kernel32.AttachConsole(ATTACH_PARENT_PROCESS)


def main() -> None:
    processes = running_setup_whisperers()
    if not processes:
        raise SystemExit(f"No running {MAIN_SCRIPT}")
    pids = {process.pid for process in processes}
    # The venv's python.exe runs the interpreter as its child on the same
    # console, so the event goes once, to the outermost of them.
    for process in processes:
        if process.ppid() not in pids:
            send_ctrl_break(process.pid)
    gone, alive = psutil.wait_procs(processes, timeout=EXIT_TIMEOUT_S)
    for process in gone:
        print(f"setup_whisperer {process.pid} stopped")
    if alive:
        raise SystemExit(f"setup_whisperer {[process.pid for process in alive]} still running after {EXIT_TIMEOUT_S:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
