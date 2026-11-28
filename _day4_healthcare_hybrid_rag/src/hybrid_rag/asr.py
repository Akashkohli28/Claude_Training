"""Local ASR via faster-whisper (optional)."""
from __future__ import annotations
import threading

_m = {}
_lock = threading.Lock()


def decode_audio(path: str):
    """Decode any container (wav/webm/ogg/mp3) to 16 kHz mono float32 with PyAV.
    Own decoder: faster-whisper's built-in one is incompatible with PyAV >= 19."""
    import av, numpy as np
    rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
    parts = []
    with av.open(path) as c:
        for fr in c.decode(audio=0):
            for out in rs.resample(fr):
                parts.append(out.to_ndarray().reshape(-1))
        for out in rs.resample(None):
            parts.append(out.to_ndarray().reshape(-1))
    return (np.concatenate(parts).astype(np.float32) / 32768.0) if parts else np.zeros(0, np.float32)


def transcribe(path: str, cfg: dict) -> str:
    name = cfg["asr"]["asr_model"]
    with _lock:
        if name not in _m:
            from faster_whisper import WhisperModel
            _m[name] = WhisperModel(name, device="cpu", compute_type="int8")
    segs, _ = _m[name].transcribe(decode_audio(path), language=cfg["asr"]["asr_language"], beam_size=5)
    return " ".join(s.text.strip() for s in segs).strip()
