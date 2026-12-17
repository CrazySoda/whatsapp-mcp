"""Local media processing: speech-to-text for voice notes/videos and video frame extraction.

Everything runs on this machine (faster-whisper on the GPU if available); no media is
sent to any external service. Transcripts are cached in transcripts.db next to this file.
"""
import ctypes
import glob
import os
import site
import sqlite3
import sys
import threading
from typing import List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DB = os.path.join(HERE, "transcripts.db")
FRAMES_DIR = os.path.join(HERE, "..", "whatsapp-bridge", "store", "frames")

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")

_model = None
_model_lock = threading.Lock()


def _log(*args):
    print(*args, file=sys.stderr, flush=True)


def _preload_cuda_libs():
    """ctranslate2 looks for cuBLAS/cuDNN on the library path; load the pip-installed ones."""
    for sp in site.getsitepackages():
        for pattern in ("nvidia/cublas/lib/libcublas*.so*", "nvidia/cudnn/lib/libcudnn*.so*"):
            for lib in sorted(glob.glob(os.path.join(sp, pattern))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _load(WhisperModel, **kw):
    """Use the already-downloaded model without contacting the Hub; download only if missing."""
    try:
        return WhisperModel(WHISPER_MODEL, local_files_only=True, **kw)
    except Exception:
        return WhisperModel(WHISPER_MODEL, **kw)


def _get_model():
    global _model
    with _model_lock:
        if _model is None:
            _preload_cuda_libs()
            import ctranslate2
            from faster_whisper import WhisperModel

            if ctranslate2.get_cuda_device_count() > 0:
                try:
                    _model = _load(WhisperModel, device="cuda", compute_type="int8_float16")
                    _log(f"Loaded Whisper {WHISPER_MODEL} on GPU")
                except Exception as e:  # fall back to CPU if the GPU is busy or libs are missing
                    _log(f"GPU load failed ({e}); using CPU")
            if _model is None:
                _model = _load(WhisperModel, device="cpu", compute_type="int8")
                _log(f"Loaded Whisper {WHISPER_MODEL} on CPU")
        return _model


def _cache():
    conn = sqlite3.connect(CACHE_DB)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS transcripts ("
        " message_id TEXT, chat_jid TEXT, language TEXT, text TEXT, duration REAL,"
        " PRIMARY KEY (message_id, chat_jid))"
    )
    return conn


def get_cached_transcript(message_id: str, chat_jid: str) -> Optional[dict]:
    with _cache() as conn:
        row = conn.execute(
            "SELECT language, text, duration FROM transcripts WHERE message_id=? AND chat_jid=?",
            (message_id, chat_jid),
        ).fetchone()
    if row:
        return {"language": row[0], "text": row[1], "duration_seconds": row[2], "cached": True}
    return None


def transcribe_file(path: str, message_id: str, chat_jid: str, language: Optional[str] = None) -> dict:
    """Transcribe an audio or video file. language: ISO code like 'bn' or 'en', or None to auto-detect."""
    cached = get_cached_transcript(message_id, chat_jid)
    if cached and not language:
        return cached
    model = _get_model()
    segments, info = model.transcribe(
        path,
        language=language or None,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
        # Bangla needs many tokens per word; Whisper caps output at ~448 tokens per window,
        # so long 30 s windows got cut off mid-sentence. Shorter windows avoid that.
        chunk_length=10,
    )
    # Decode all segments' tokens together: Bangla characters span several byte-level
    # tokens, and decoding segment by segment can split a character ("\ufffd").
    segments = list(segments)
    tokens = [t for s in segments for t in s.tokens if t < 50257 or t < model.hf_tokenizer.token_to_id("<|endoftext|>")]
    try:
        text = model.hf_tokenizer.decode(tokens).strip()
    except Exception:
        text = " ".join(s.text.strip() for s in segments).strip()
    text = text.replace("\ufffd", "").strip()
    result = {
        "language": info.language if text else None,
        "language_probability": round(info.language_probability, 2),
        "duration_seconds": round(info.duration, 1),
        "text": text or "(no speech detected)",
        "cached": False,
    }
    with _cache() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO transcripts VALUES (?,?,?,?,?)",
            (message_id, chat_jid, info.language, result["text"], result["duration_seconds"]),
        )
    return result


def extract_video_frames(path: str, message_id: str, count: int = 4) -> List[str]:
    """Save `count` evenly spaced frames of a video as JPEGs and return their paths."""
    import av

    count = max(1, min(count, 12))
    out_dir = os.path.abspath(FRAMES_DIR)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        duration = float(container.duration / av.time_base) if container.duration else None
        if duration:
            targets = [duration * (i + 0.5) / count for i in range(count)]
            for i, t in enumerate(targets):
                container.seek(int(t / stream.time_base), stream=stream, any_frame=False, backward=True)
                for frame in container.decode(stream):
                    if frame.time is None or frame.time >= t - 0.05:
                        p = os.path.join(out_dir, f"{message_id}_{i + 1}.jpg")
                        frame.to_image().save(p, quality=85)
                        paths.append(p)
                        break
        else:  # unknown duration: take the first `count` keyframes
            stream.codec_context.skip_frame = "NONKEY"
            for i, frame in enumerate(container.decode(stream)):
                if i >= count:
                    break
                p = os.path.join(out_dir, f"{message_id}_{i + 1}.jpg")
                frame.to_image().save(p, quality=85)
                paths.append(p)
    return paths
