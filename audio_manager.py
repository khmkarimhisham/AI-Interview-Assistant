import subprocess
import threading
import queue
import time
import numpy as np
import speech_recognition as sr
from faster_whisper import WhisperModel
import logging

# Suppress annoying CTranslate2/faster-whisper logs
logging.getLogger("faster_whisper").setLevel(logging.ERROR)

def _run(cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def get_default_devices() -> tuple[str | None, str | None]:
    mic = _run("pactl get-default-source") or None
    sink = _run("pactl get-default-sink") or None
    monitor = f"{sink}.monitor" if sink else None
    return mic, monitor


class AudioSourceListener:
    """
    Captures audio from a single PulseAudio/PipeWire source using `parec`.
    Performs simple energy-based VAD to segment speech, then pushes raw PCM
    bytes onto a shared queue for transcription.
    """

    CHUNK_BYTES   = 3200    # 0.1 s at 16 kHz, 16-bit mono
    SAMPLE_RATE   = 16_000
    SAMPLE_WIDTH  = 2       # bytes (int16)

    def __init__(
        self,
        source_name: str,
        label: str,
        out_queue: queue.Queue,
        silence_sec: float = 1.2,
        min_speech_sec: float = 0.4,
        max_speech_sec: float = 12.0,
    ):
        self.source_name  = source_name
        self.label        = label
        self.out_queue    = out_queue

        self._silence_limit   = int(silence_sec    / 0.1)
        self._min_chunks      = int(min_speech_sec / 0.1)
        self._max_chunks      = int(max_speech_sec / 0.1)

        self._threshold  = 400   # calibrated dynamically
        self._running    = False
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None  = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True, name=f"listener-{self.label}")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._process:
            try:
                self._process.terminate()
                self._process.wait(timeout=2)
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=3)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _parec_cmd(self) -> list[str]:
        return ["parec", "-d", self.source_name, "--format=s16le", "--rate=16000", "--channels=1"]

    def _calibrate(self):
        """Measure ambient noise floor for 0.8 s to set VAD threshold."""
        proc = None
        rms_vals: list[float] = []
        try:
            proc = subprocess.Popen(self._parec_cmd(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            for _ in range(8):   # 8 × 0.1 s = 0.8 s
                chunk = proc.stdout.read(self.CHUNK_BYTES)
                if not chunk:
                    break
                data = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
                rms_vals.append(float(np.sqrt(np.mean(data ** 2))))
        finally:
            if proc:
                proc.terminate()
                proc.wait()

        if rms_vals:
            avg = float(np.mean(rms_vals))
            std = float(np.std(rms_vals))
            self._threshold = max(280, int(avg + 3 * std + 80))

    def _loop(self):
        try:
            self._calibrate()

            proc = subprocess.Popen(
                self._parec_cmd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            self._process = proc

            buf: list[bytes] = []
            silence_n       = 0
            speaking        = False

            while self._running:
                try:
                    chunk = proc.stdout.read(self.CHUNK_BYTES)
                except Exception:
                    break
                if not chunk:
                    time.sleep(0.01)
                    continue

                data = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
                rms  = float(np.sqrt(np.mean(data ** 2)))
                loud = rms > self._threshold

                if loud:
                    speaking  = True
                    silence_n = 0
                    buf.append(chunk)
                    
                    if len(buf) % 10 == 0 and len(buf) >= self._min_chunks:
                        self.out_queue.put((self.label, b"".join(buf), False))
                else:
                    if speaking:
                        buf.append(chunk)
                        silence_n += 1
                        
                        if len(buf) % 10 == 0 and len(buf) >= self._min_chunks:
                            self.out_queue.put((self.label, b"".join(buf), False))
                            
                        if silence_n >= self._silence_limit:
                            # Trim trailing silence
                            speech = buf[:-silence_n]
                            if len(speech) >= self._min_chunks:
                                self.out_queue.put((self.label, b"".join(speech), True))
                            buf       = []
                            silence_n = 0
                            speaking  = False
                    # else: quiet — discard

                # Hard cap to prevent runaway buffers
                if speaking and len(buf) >= self._max_chunks:
                    self.out_queue.put((self.label, b"".join(buf), True))
                    buf       = []
                    silence_n = 0
                    # keep speaking=True to continue the utterance

        except Exception as e:
            self.out_queue.put(("Error", f"[{self.label}] listener crash: {e}", True))
        finally:
            if self._process:
                try:
                    self._process.terminate()
                except Exception:
                    pass


class AudioManager:
    """
    Manages two AudioSourceListeners (mic + system monitor) and a single
    background transcription worker thread.
    """

    def __init__(self, on_transcript):
        self.on_transcript   = on_transcript
        self._q              = queue.Queue()
        # Initialize faster-whisper (small.en has better accuracy and fewer hallucinations than base)
        self._model          = WhisperModel("small.en", device="cpu", compute_type="int8")
        self._mic_listener: AudioSourceListener | None  = None
        self._sys_listener: AudioSourceListener | None  = None
        self._worker: threading.Thread | None           = None
        self._running        = False

    def start(self):
        self._running = True
        mic, monitor  = get_default_devices()

        if mic:
            self._mic_listener = AudioSourceListener(mic, "You", self._q)
            self._mic_listener.start()

        if monitor:
            self._sys_listener = AudioSourceListener(monitor, "Interviewer", self._q)
            self._sys_listener.start()

        self._worker = threading.Thread(target=self._transcribe_loop, daemon=True, name="transcriber")
        self._worker.start()

    def stop(self):
        self._running = False
        if self._mic_listener:
            self._mic_listener.stop()
        if self._sys_listener:
            self._sys_listener.stop()
        self._q.put((None, None, True))   # unblock worker
        if self._worker:
            self._worker.join(timeout=3)

    # ------------------------------------------------------------------
    # Transcription worker
    # ------------------------------------------------------------------

    def _transcribe_loop(self):
        while self._running:
            try:
                label, data, is_final = self._q.get(timeout=1)
            except queue.Empty:
                continue

            if label is None:
                break
            if label == "Error":
                self.on_transcript("System", str(data), True)
                continue
                
            # Skip this partial if there are newer items in the queue to avoid lag buildup
            if not is_final and not self._q.empty():
                continue

            text = self._transcribe(data)
            if text:
                self.on_transcript(label, text, is_final)

    def _transcribe(self, pcm_bytes: bytes) -> str | None:
        try:
            # Convert 16-bit PCM bytes to float32 numpy array normalized between -1.0 and 1.0
            audio_data = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Run faster-whisper
            segments, _ = self._model.transcribe(audio_data, beam_size=5, vad_filter=True, condition_on_previous_text=False)
            
            # Filter out segments that are likely just noise/silence hallucinations
            valid_texts = []
            for segment in segments:
                if segment.no_speech_prob < 0.6:
                    valid_texts.append(segment.text)
                    
            text = " ".join(valid_texts).strip()
            return text if text else None
        except Exception as e:
            return f"[STT error: {e}]"
