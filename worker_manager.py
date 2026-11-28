"""Process-isolated inference worker manager.

Ensures at most one heavy runtime (TensorFlow classification or PyTorch/Ultralytics
axle detection) is alive in memory at any point in time.
"""

from collections import deque
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKER_SCRIPT = os.path.join(BASE_DIR, "inference_worker.py")
WORKER_IDLE_SECONDS = 120.0
WORKER_TIMEOUT_SECONDS = 180.0


class WorkerManager:
    """Manages a single switchable inference worker subprocess."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._mode = None
        self._model_name = None
        self._stderr_tail = deque(maxlen=40)
        self._idle_timer = None
        self._last_used = 0.0

    def _cancel_timer(self):
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_reap(self):
        self._cancel_timer()
        self._last_used = time.monotonic()
        timer = threading.Timer(WORKER_IDLE_SECONDS, self._reap_if_idle)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _reap_if_idle(self):
        with self._lock:
            if self._proc is not None and (time.monotonic() - self._last_used) >= (WORKER_IDLE_SECONDS - 1.0):
                self._stop_locked()

    def _drain_stderr(self, pipe, tail):
        try:
            for line in pipe:
                stripped = line.rstrip()
                if stripped:
                    tail.append(stripped)
        except Exception:
            pass

    def _stop_locked(self):
        self._cancel_timer()
        proc = self._proc
        self._proc = None
        self._mode = None
        self._model_name = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def _read_line_with_timeout(self, pipe, timeout):
        result = []
        err = []

        def _reader():
            try:
                result.append(pipe.readline())
            except Exception as exc:
                err.append(exc)

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError(f"Worker timed out after {timeout:.0f}s")
        if err:
            raise err[0]
        return result[0] if result else ""

    def _ensure_worker_locked(self, mode, model_name):
        if (
            self._proc is not None
            and self._proc.poll() is None
            and self._mode == mode
            and self._model_name == model_name
        ):
            return

        # Terminate the previous worker first so OS reclaims all framework memory.
        self._stop_locked()
        self._stderr_tail.clear()

        proc = subprocess.Popen(
            [sys.executable, "-u", WORKER_SCRIPT, mode, model_name],
            cwd=BASE_DIR,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(proc.stderr, self._stderr_tail),
            daemon=True,
        )
        stderr_thread.start()

        self._proc = proc
        self._mode = mode
        self._model_name = model_name

        ready_line = self._read_line_with_timeout(proc.stdout, WORKER_TIMEOUT_SECONDS)
        if not ready_line:
            stderr_msg = "\n".join(self._stderr_tail)
            self._stop_locked()
            raise RuntimeError(f"Worker failed to start ({mode}/{model_name}). {stderr_msg}")

        ready_msg = json.loads(ready_line)
        if ready_msg.get("status") != "ready":
            err_detail = ready_msg.get("error") or "\n".join(self._stderr_tail)
            self._stop_locked()
            raise RuntimeError(f"Worker initialization error ({mode}/{model_name}): {err_detail}")

    def _request(self, mode, model_name, payload):
        with self._lock:
            self._cancel_timer()
            last_error = None
            for attempt in range(2):
                try:
                    self._ensure_worker_locked(mode, model_name)
                    self._proc.stdin.write(json.dumps(payload) + "\n")
                    self._proc.stdin.flush()
                    resp_line = self._read_line_with_timeout(self._proc.stdout, WORKER_TIMEOUT_SECONDS)
                    if not resp_line:
                        stderr_msg = "\n".join(self._stderr_tail)
                        self._stop_locked()
                        raise RuntimeError(f"Worker exited unexpectedly ({mode}/{model_name}). {stderr_msg}")
                    resp = json.loads(resp_line)
                    if not resp.get("ok"):
                        raise RuntimeError(resp.get("error", "Unknown worker inference error"))
                    self._schedule_idle_reap()
                    return resp
                except (BrokenPipeError, OSError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
                    last_error = exc
                    self._stop_locked()
                    if attempt == 0 and isinstance(exc, (BrokenPipeError, TimeoutError)):
                        continue
                    raise RuntimeError(str(last_error)) from last_error

    def classify(self, image_bytes, model_name):
        tmp_fd, tmp_in = tempfile.mkstemp(suffix=".img")
        os.close(tmp_fd)
        try:
            with open(tmp_in, "wb") as f:
                f.write(image_bytes)
            return self._request("classify", model_name, {"image_path": tmp_in})
        finally:
            if os.path.exists(tmp_in):
                os.remove(tmp_in)

    def detect_axles(self, image_bytes, model_name, conf_threshold):
        in_fd, tmp_in = tempfile.mkstemp(suffix=".img")
        os.close(in_fd)
        out_fd, tmp_out = tempfile.mkstemp(suffix=".png")
        os.close(out_fd)
        try:
            with open(tmp_in, "wb") as f:
                f.write(image_bytes)
            resp = self._request(
                "axle",
                model_name,
                {"image_path": tmp_in, "output_path": tmp_out, "conf": float(conf_threshold)},
            )
            with open(tmp_out, "rb") as f:
                annotated_bytes = f.read()
            return int(resp["axle_count"]), annotated_bytes, bool(resp.get("upscaled", False))
        finally:
            for path in (tmp_in, tmp_out):
                if os.path.exists(path):
                    os.remove(path)

    def shutdown(self):
        with self._lock:
            self._stop_locked()
