"""
speech.py
---------
Cross-platform, crash-safe, persistent FIFO offline text-to-speech module.

Why platform-specific driver handling is necessary:
- On macOS (darwin), pyttsx3's NSSpeechSynthesizer driver shares AppKit's
  NSRunLoop with CustomTkinter/Tkinter/OpenCV. Calling engine.runAndWait()
  causes "run loop already started" errors or silently terminates the GUI's
  main event loop right after speaking the first letter.
  -> On macOS, the persistent queue worker speaks via macOS's built-in offline
     `say` command in an isolated subprocess (zero NSRunLoop conflict).
- On Windows 10/11 (win32), the persistent queue worker initializes pyttsx3
  with `driverName="sapi5"` ONCE inside the dedicated worker thread (with
  pythoncom.CoInitialize()) and reuses it for every queued utterance.
- On Linux, the persistent queue worker initializes pyttsx3 ONCE and reuses it.

No internet connection or paid API is used on any platform.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable

# Moderate and clear speaking rate (words per minute)
DEFAULT_SPEECH_RATE = 150
DEFAULT_VOLUME = 1.0
SPEECH_TIMEOUT_SECONDS = 15


class SpeechQueueWorker:
    """Persistent, thread-safe FIFO speech queue that never terminates the GUI."""

    def __init__(
        self,
        rate: int = DEFAULT_SPEECH_RATE,
        volume: float = DEFAULT_VOLUME,
    ) -> None:
        self.rate = rate
        self.volume = volume
        self._queue: queue.Queue[
            tuple[str, Callable[[bool, str], None] | None] | None
        ] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the single persistent background worker if not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run_loop,
                name="SignSpeakSpeechWorker",
                daemon=True,
            )
            self._thread.start()

    def enqueue(
        self,
        text: str,
        on_complete: Callable[[bool, str], None] | None = None,
    ) -> bool:
        """Queue text without blocking the webcam loop or GUI."""
        cleaned_text = str(text).strip() if text is not None else ""
        if not cleaned_text:
            if on_complete is not None:
                try:
                    on_complete(False, "No text to speak. Build a word first.")
                except Exception:
                    pass
            return False

        self.start()
        self._queue.put((cleaned_text, on_complete))
        return True

    def stop(self) -> None:
        """Signal the worker thread to exit cleanly when the app closes."""
        self._queue.put(None)

    def wait_until_done(self, timeout: float | None = None) -> None:
        """Wait for queued speech items to finish (useful for tests/CLI)."""
        if timeout is None:
            self._queue.join()
            return

        end_time = time.time() + timeout
        while self._queue.unfinished_tasks > 0 and time.time() < end_time:
            time.sleep(0.05)

    def _create_pyttsx3_engine(self):
        """Initialize pyttsx3 ONCE (explicitly using SAPI5 on Windows)."""
        import pyttsx3

        if sys.platform == "win32":
            engine = pyttsx3.init(driverName="sapi5")
        else:
            engine = pyttsx3.init()

        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        return engine

    def _speak_macos(self, text: str) -> tuple[bool, str]:
        """Speak offline on macOS using an isolated subprocess (never touches GUI NSRunLoop)."""
        if shutil.which("say") is None:
            return False, "macOS built-in offline 'say' command not found."

        try:
            subprocess.run(
                ["say", "-r", str(int(self.rate)), "--", text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=SPEECH_TIMEOUT_SECONDS,
                text=True,
            )
            return True, f"Spoke: '{text}'"
        except subprocess.TimeoutExpired:
            return False, f"Speech timed out after {SPEECH_TIMEOUT_SECONDS}s."
        except subprocess.CalledProcessError as error:
            details = (error.stderr or "").strip() or str(error)
            return False, f"macOS speech failed: {details}"
        except Exception as error:
            return False, f"macOS speech error: {error}"

    def _speak_pyttsx3(self, engine, text: str) -> tuple[bool, str, object]:
        """Speak offline using the persistent pyttsx3 engine (Windows SAPI5 / Linux)."""
        try:
            if engine is None:
                engine = self._create_pyttsx3_engine()
            engine.say(text)
            engine.runAndWait()
            return True, f"Spoke: '{text}'", engine
        except Exception as first_error:
            print(f"[Speech Error] {first_error}", file=sys.stderr)
            try:
                if engine is not None:
                    engine.stop()
            except Exception:
                pass
            try:
                engine = self._create_pyttsx3_engine()
                engine.say(text)
                engine.runAndWait()
                return True, f"Spoke: '{text}'", engine
            except Exception as second_error:
                print(f"[Speech Retry Error] {second_error}", file=sys.stderr)
                return (
                    False,
                    f"Speech engine error: {second_error}",
                    None,
                )

    def _run_loop(self) -> None:
        """Persistent loop that stays alive across all speech requests."""
        com_initialized = False
        if sys.platform == "win32":
            try:
                import pythoncom

                pythoncom.CoInitialize()
                com_initialized = True
            except ImportError:
                pass

        engine = None
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is None:
                        break
                    text, on_complete = item

                    if sys.platform == "darwin":
                        success, message = self._speak_macos(text)
                    else:
                        success, message, engine = self._speak_pyttsx3(engine, text)

                    if not success:
                        print(f"[Speech Warning] {message}", file=sys.stderr)

                    if on_complete is not None:
                        try:
                            on_complete(success, message)
                        except Exception as cb_err:
                            print(f"[Speech Callback Error] {cb_err}", file=sys.stderr)
                finally:
                    self._queue.task_done()
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if com_initialized:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass


# Shared singleton worker so the entire application uses ONE persistent queue.
_default_worker = SpeechQueueWorker()


def enqueue_speech(
    text: str,
    on_complete: Callable[[bool, str], None] | None = None,
) -> bool:
    """Queue text for non-blocking offline speech without stopping the GUI."""
    return _default_worker.enqueue(text, on_complete=on_complete)


def speak_text(
    text: str,
    rate: int = DEFAULT_SPEECH_RATE,
    volume: float = DEFAULT_VOLUME,
) -> tuple[bool, str]:
    """Synchronously speak one text string offline (for CLI tests)."""
    cleaned_text = str(text).strip() if text is not None else ""
    if not cleaned_text:
        return False, "No text to speak. Build a word first."

    result: list[tuple[bool, str]] = []
    done_event = threading.Event()

    def _done(ok: bool, msg: str) -> None:
        result.append((ok, msg))
        done_event.set()

    temp_worker = SpeechQueueWorker(rate=rate, volume=volume)
    temp_worker.enqueue(cleaned_text, on_complete=_done)
    temp_worker.stop()
    done_event.wait(timeout=SPEECH_TIMEOUT_SECONDS + 2)

    if not result:
        return False, "Speech timed out without response."
    return result[0]


def speak_text_async(
    text: str,
    rate: int = DEFAULT_SPEECH_RATE,
    on_complete: Callable[[bool, str], None] | None = None,
) -> bool:
    """Backwards-compatible wrapper that enqueues speech on the shared FIFO queue."""
    _ = rate
    return enqueue_speech(text, on_complete=on_complete)


def shutdown_speech() -> None:
    """Stop the shared speech worker cleanly when the application exits."""
    _default_worker.stop()


if __name__ == "__main__":
    words = sys.argv[1:] if len(sys.argv) > 1 else ["B", "A", "C", "F", "D", "E"]
    print(f"Testing persistent offline speech queue with sequence: {words}")
    for w in words:
        ok, msg = speak_text(w)
        print(("[OK] " if ok else "[ERROR] ") + msg)
