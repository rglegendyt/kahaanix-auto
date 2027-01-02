"""Multi-voice narration synthesis (Kokoro-82M CPU for EN & HI + edge-tts fallback)."""
import asyncio
import json
import random
import subprocess
from pathlib import Path

import edge_tts
import numpy as np

from .config import LANGUAGES, VOICE_MAPS, EpisodeConfig

KOKORO_PIPE = None
KOKORO_PIPE_HI = None
_DEAD_EDGE_VOICES: set[str] = set()

KOKORO_VOICES = {
    "narrator": "am_michael",
    "male_lead": "am_adam",
    "mc": "am_adam",
    "villain": "bm_george",
    "father": "bm_lewis",
    "female": "af_heart",
    "female_lead": "af_heart",
    "system": "bf_emma",
}
KOKORO_VOICES_HI = {
    "narrator": "hm_omega",
    "male_lead": "hm_omega",
    "mc": "hm_omega",
    "villain": "hm_psi",
    "father": "hm_psi",
    "female": "hf_alpha",
    "female_lead": "hf_alpha",
    "system": "hf_beta",
}


def audio_dur(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(r.stdout)["format"]["duration"])


def _synth_kokoro(text: str, speaker: str, out_wav: Path, lang: str = "en") -> None:
    import soundfile as sf

    pipe = KOKORO_PIPE_HI if lang == "hi" else KOKORO_PIPE
    voice_map = KOKORO_VOICES_HI if lang == "hi" else KOKORO_VOICES
    default_voice = "hm_omega" if lang == "hi" else "am_michael"
    voice_name = voice_map.get(speaker, default_voice)
    chunks = []
    for _, _, audio in pipe(text, voice=voice_name, speed=0.98):
        chunks.append(np.asarray(audio, dtype=np.float32))
    if not chunks:
        raise RuntimeError(f"Kokoro ({lang}) returned empty audio")
    raw_tmp = out_wav.with_suffix(".raw.wav")
    sf.write(str(raw_tmp), np.concatenate(chunks), 24000)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_tmp), "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_tmp.unlink(missing_ok=True)


async def _synth_line(text: str, speaker: str, lang: str, out_wav: Path, sem: asyncio.Semaphore, retries: int = 6) -> None:
    clean = " ".join(text.strip().split())
    if (lang == "en" and KOKORO_PIPE is not None) or (lang == "hi" and KOKORO_PIPE_HI is not None):
        try:
            async with sem:
                await asyncio.to_thread(_synth_kokoro, clean, speaker, out_wav, lang)
            if out_wav.exists() and out_wav.stat().st_size > 1000:
                return
        except Exception as e:
            print(f"  [Kokoro fallback -> edge-tts] {lang}/{speaker}: {e}", flush=True)
    voice, rate, pitch = VOICE_MAPS[lang].get(speaker, VOICE_MAPS[lang]["narrator"])
    fallback_voice = "hi-IN-MadhurNeural" if lang == "hi" else "en-US-AndrewNeural"
    if voice in _DEAD_EDGE_VOICES:
        voice = fallback_voice
    tmp_mp3 = out_wav.with_suffix(".edge.mp3")
    async with sem:
        for attempt in range(1, retries + 1):
            if voice in _DEAD_EDGE_VOICES:
                use_voice, use_rate, use_pitch = fallback_voice, "+0%", "+0Hz"
            elif attempt < retries - 1:
                use_voice, use_rate, use_pitch = voice, rate, pitch
            elif attempt == retries - 1:
                use_voice, use_rate, use_pitch = voice, "+0%", "+0Hz"
            else:
                use_voice, use_rate, use_pitch = fallback_voice, "+0%", "+0Hz"
            try:
                await edge_tts.Communicate(text=clean, voice=use_voice, rate=use_rate, pitch=use_pitch).save(str(tmp_mp3))
                if tmp_mp3.exists() and tmp_mp3.stat().st_size > 500:
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    tmp_mp3.unlink(missing_ok=True)
                    if out_wav.exists() and out_wav.stat().st_size > 1000:
                        return
            except Exception as e:
                tmp_mp3.unlink(missing_ok=True)
                err_str = str(e)
                if "close code 1007" in err_str and use_voice != fallback_voice:
                    print(f"  [edge-tts] Dropping unsupported voice {use_voice} (1007) -> using {fallback_voice}", flush=True)
                    _DEAD_EDGE_VOICES.add(use_voice)
                    continue
                if attempt == retries:
                    raise RuntimeError(f"TTS failed ({lang}/{speaker}): {e}")
                wait = min(30.0, 2.0 * (2 ** (attempt - 1))) + random.uniform(0.3, 1.5)
                print(f"  [edge-tts retry {attempt}/{retries}] {lang}/{speaker} ({use_voice}) ({e}) — waiting {wait:.1f}s", flush=True)
                await asyncio.sleep(wait)


async def _synth_scene(cfg: EpisodeConfig, s: dict, lang: str, sem: asyncio.Semaphore, gap_wav: Path, tail_wav: Path) -> tuple[str, float]:
    lang_dir = cfg.audio_dir / lang
    final_wav = lang_dir / f"{s['id']}.wav"
    if final_wav.exists() and final_wav.stat().st_size > 2000:
        return s["id"], audio_dur(final_wav)

    lines = s.get(f"lines_{lang}") or [{"speaker": "narrator", "text": s[f"narration_{lang}"]}]
    parts = []
    for li, ln in enumerate(lines):
        txt = ln.get("text", "").strip()
        if not txt:
            continue
        part_wav = lang_dir / f"_tmp_{s['id']}_{li:02d}.wav"
        await _synth_line(txt, ln.get("speaker", "narrator"), lang, part_wav, sem)
        parts.append(part_wav)

    if not parts:
        raise RuntimeError(f"No speech text for {s['id']} ({lang})")

    lst = lang_dir / f"_lst_{s['id']}.txt"
    entries = []
    for idx_p, p in enumerate(parts):
        entries.append(f"file '{p.as_posix()}'")
        if idx_p < len(parts) - 1:
            entries.append(f"file '{gap_wav.as_posix()}'")
    entries.append(f"file '{tail_wav.as_posix()}'")
    lst.write_text("\n".join(entries), encoding="utf-8")

    # Lossless PCM WAV concat (sample-accurate, zero MP3 encoder padding or DTS drift)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(final_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for p in parts:
        p.unlink(missing_ok=True)
    lst.unlink(missing_ok=True)
    return s["id"], audio_dur(final_wav)


async def generate_all_tts(cfg: EpisodeConfig, script_data: dict) -> None:
    global KOKORO_PIPE, KOKORO_PIPE_HI
    if "en" in LANGUAGES:
        try:
            from kokoro import KPipeline

            KOKORO_PIPE = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
            print("[TTS] Kokoro-82M loaded for English narration!", flush=True)
        except Exception as e:
            print(f"[TTS] Kokoro-82M (EN) unavailable ({e}) — falling back to natural edge-tts.", flush=True)
            KOKORO_PIPE = None
    if "hi" in LANGUAGES:
        try:
            from kokoro import KPipeline

            KOKORO_PIPE_HI = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M")
            print("[TTS] Kokoro-82M loaded for Hindi narration (hm_omega/hm_psi/hf_alpha)!", flush=True)
        except Exception as e:
            print(f"[TTS] Kokoro-82M (HI) unavailable ({e}) — falling back to edge-tts Hindi.", flush=True)
            KOKORO_PIPE_HI = None

    gap_wav = cfg.audio_dir / "_gap_320ms.wav"
    tail_wav = cfg.audio_dir / "_tail_450ms.wav"
    for p, d in ((gap_wav, 0.32), (tail_wav, 0.45)):
        if not p.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", str(d), "-c:a", "pcm_s16le", str(p)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    for lang in LANGUAGES:
        sem = asyncio.Semaphore(2)
        results = await asyncio.gather(*[_synth_scene(cfg, s, lang, sem, gap_wav, tail_wav) for s in script_data["scenes"]])
        durations = dict(results)
        (cfg.work_dir / f"durations_{lang}.json").write_text(json.dumps(durations, indent=2), encoding="utf-8")
        print(f"[{lang.upper()}] TTS complete (lossless 44.1kHz WAV): {sum(durations.values())/60:.2f} min across {len(durations)} scenes", flush=True)
