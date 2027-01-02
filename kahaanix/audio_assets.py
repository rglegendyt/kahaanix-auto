"""Copyright-free mood BGM (Jamendo API or local ambient pads) + procedural SFX & ambience."""
import subprocess
from pathlib import Path

import numpy as np
import requests

from .config import EpisodeConfig, get_secret

MOOD_QUERIES = {
    "dramatic": "cinematic dramatic orchestral",
    "emotional": "sad emotional piano violin",
    "luxury": "luxury lounge ambient bass",
    "tension": "dark suspense thriller",
}


def _download_jamendo_bgm(query: str, out_raw: Path) -> str:
    cid = get_secret("JAMENDO_CLIENT_ID")
    if not cid:
        raise RuntimeError("JAMENDO_CLIENT_ID not set")
    r = requests.get(
        "https://api.jamendo.com/v3.0/tracks/",
        params={
            "client_id": cid,
            "format": "json",
            "limit": 5,
            "search": query,
            "tags": query.split()[0],
            "audiodownload_allowed": "true",
        },
        timeout=25,
    )
    r.raise_for_status()
    for tr in r.json().get("results", []):
        url = tr.get("audio") or tr.get("audiodownload") or ""
        if url:
            ar = requests.get(url, timeout=60)
            ar.raise_for_status()
            out_raw.write_bytes(ar.content)
            return tr.get("name", query)
    raise RuntimeError(f'No Jamendo tracks for "{query}"')


def _make_ambient_pad_mp3(mood: str, out_mp3: Path, duration: int = 48) -> None:
    """Synthesize a warm, subtle, 100% copyright-free cinematic ambient pad (no API key needed)."""
    import scipy.io.wavfile as wavfile

    sr = 44100
    t = np.linspace(0, duration, sr * duration, endpoint=False, dtype=np.float32)
    chords = {
        "dramatic":  [110.0, 130.81, 164.81, 196.0],
        "emotional": [130.81, 155.56, 196.0, 233.08],
        "luxury":    [146.83, 174.61, 220.0, 261.63],
        "tension":   [92.50, 110.0, 138.59, 164.81],
    }
    freqs = chords.get(mood, chords["dramatic"])
    left = np.zeros_like(t)
    right = np.zeros_like(t)
    for i, f in enumerate(freqs):
        lfo = 0.72 + 0.28 * np.sin(2 * np.pi * (0.045 + 0.015 * i) * t + i * 1.1)
        detune = 0.22 if i % 2 == 0 else -0.22
        # Soft fundamental + gentle warm sub/octave harmonics
        tone_l = np.sin(2 * np.pi * f * t) * 0.56 + np.sin(2 * np.pi * (f * 2.0) * t) * 0.08 + np.sin(2 * np.pi * (f * 0.5) * t) * 0.12
        tone_r = np.sin(2 * np.pi * (f + detune) * t) * 0.56 + np.sin(2 * np.pi * ((f + detune) * 2.0) * t) * 0.08 + np.sin(2 * np.pi * ((f + detune) * 0.5) * t) * 0.12
        pan = 0.35 + 0.30 * (i / max(1, len(freqs) - 1))
        left += tone_l * lfo * (1.0 - pan * 0.35)
        right += tone_r * lfo * (0.65 + pan * 0.35)
    # Very gentle slow movement (avoids distracting pumping)
    if mood in ("tension", "dramatic"):
        pulse = 0.84 + 0.16 * np.sin(2 * np.pi * (0.18 if mood == "tension" else 0.11) * t)
        left *= pulse
        right *= pulse
    # Subtle soft noise floor for organic room warmth
    rng = np.random.default_rng(101 + len(mood))
    air = rng.normal(0.0, 0.012, len(t)).astype(np.float32)
    left += air
    right += np.roll(air, 17)
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-8
    raw_wav = out_mp3.with_suffix(".wav")
    wavfile.write(str(raw_wav), sr, np.int16((stereo / peak) * 18000))
    fade_out_st = max(0.0, duration - 1.0)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_wav),
            "-af", f"highpass=f=45,lowpass=f=760,aecho=0.8:0.72:180|260:0.20|0.16,afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.1f}:d=1.0,loudnorm=I=-22:TP=-2:LRA=8",
            "-ar", "44100", "-ac", "2", "-b:a", "192k", str(out_mp3),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_wav.unlink(missing_ok=True)


def prepare_audio_assets(cfg: EpisodeConfig) -> dict:
    import scipy.io.wavfile as wavfile

    assets: dict[str, Path] = {}
    for mood, query in MOOD_QUERIES.items():
        mp3_out = cfg.bgm_dir / f"{mood}.mp3"
        if mp3_out.exists() and mp3_out.stat().st_size > 10_000:
            assets[mood] = mp3_out
            continue

        raw_mp3 = cfg.bgm_dir / f"{mood}_raw.mp3"
        fetched = False
        if get_secret("JAMENDO_CLIENT_ID"):
            try:
                label = _download_jamendo_bgm(query, raw_mp3)
                fetched = raw_mp3.exists() and raw_mp3.stat().st_size > 10_000
                print(f'  [jamendo] Downloaded "{mood}": {label}')
            except Exception as e:
                print(f'  [jamendo] "{mood}" failed ({e}) — using cinematic ambient pad.')

        if fetched:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(raw_mp3), "-t", "30",
                    "-af", "afade=t=in:st=0:d=1.5,afade=t=out:st=28.0:d=2.0,loudnorm=I=-20:TP=-2:LRA=11",
                    "-ar", "44100", "-ac", "2", "-b:a", "128k", str(mp3_out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            raw_mp3.unlink(missing_ok=True)
        else:
            print(f'  [BGM] Generating copyright-free cinematic ambient pad for "{mood}"...')
            _make_ambient_pad_mp3(mood, mp3_out, duration=30)
        assets[mood] = mp3_out

    whoosh_mp3 = cfg.bgm_dir / "whoosh.mp3"
    if not whoosh_mp3.exists():
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "anoisesrc=d=0.45:c=pink:r=44100:a=0.6",
                "-af", "lowpass=f=1400,highpass=f=180,afade=t=in:st=0:d=0.18:curve=qsin,afade=t=out:st=0.18:d=0.27:curve=esin",
                "-ac", "2", "-b:a", "128k", str(whoosh_mp3),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    assets["whoosh"] = whoosh_mp3

    def _save_sfx(name: str, samples: np.ndarray, af_chain: str, sr: int = 44100) -> None:
        out_p = cfg.bgm_dir / f"{name}.mp3"
        if not out_p.exists():
            peak = float(np.max(np.abs(samples))) + 1e-8
            wav_tmp = cfg.bgm_dir / f"_{name}_tmp.wav"
            wavfile.write(str(wav_tmp), sr, np.int16((samples / peak) * 26000))
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wav_tmp), "-af", af_chain, "-ar", "44100", "-ac", "2", "-b:a", "128k", str(out_p)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            wav_tmp.unlink(missing_ok=True)
        assets[name] = out_p

    sr = 44100
    t_imp = np.linspace(0, 0.75, int(sr * 0.75), endpoint=False, dtype=np.float32)
    freq_env = 120.0 * np.exp(-6.0 * t_imp) + 38.0
    imp = np.sin(2 * np.pi * np.cumsum(freq_env) / sr) * np.exp(-5.0 * t_imp)
    _save_sfx("impact", imp, "lowpass=f=450,afade=t=out:st=0.5:d=0.25")

    t_rng = np.linspace(0, 0.9, int(sr * 0.9), endpoint=False, dtype=np.float32)
    env_r = np.where((t_rng % 0.45) < 0.28, np.exp(-4.0 * (t_rng % 0.45)), 0.0)
    rng_sig = (np.sin(2 * np.pi * 880 * t_rng) + 0.5 * np.sin(2 * np.pi * 1175 * t_rng)) * env_r
    _save_sfx("ring", rng_sig, "afade=t=out:st=0.75:d=0.15")

    t_hb = np.linspace(0, 1.4, int(sr * 1.4), endpoint=False, dtype=np.float32)
    hb1 = np.sin(2 * np.pi * 58 * t_hb) * np.exp(-18.0 * np.maximum(0.0, t_hb - 0.05)) * (t_hb >= 0.05)
    hb2 = 0.75 * np.sin(2 * np.pi * 52 * t_hb) * np.exp(-20.0 * np.maximum(0.0, t_hb - 0.34)) * (t_hb >= 0.34)
    _save_sfx("heartbeat", hb1 + hb2, "lowpass=f=220,afade=t=out:st=1.1:d=0.3")

    amb_specs = {
        "amb_rain": (
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "anoisesrc=d=12:c=pink:r=44100:a=0.45",
             "-af", "highpass=f=450,lowpass=f=3200,tremolo=f=0.25:d=0.25,afade=t=in:st=0:d=0.6,afade=t=out:st=11.4:d=0.6",
             "-ar", "44100", "-ac", "2", "-b:a", "96k"],
        ),
        "amb_room": (
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "anoisesrc=d=12:c=brown:r=44100:a=0.35",
             "-af", "lowpass=f=420,highpass=f=50,afade=t=in:st=0:d=0.6,afade=t=out:st=11.4:d=0.6",
             "-ar", "44100", "-ac", "2", "-b:a", "96k"],
        ),
        "amb_crowd": (
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "anoisesrc=d=12:c=pink:r=44100:a=0.40",
             "-af", "bandpass=f=650:width_type=h:w=550,tremolo=f=1.6:d=0.35,afade=t=in:st=0:d=0.6,afade=t=out:st=11.4:d=0.6",
             "-ar", "44100", "-ac", "2", "-b:a", "96k"],
        ),
    }
    for amb_name, (cmd_base,) in amb_specs.items():
        amb_p = cfg.bgm_dir / f"{amb_name}.mp3"
        if not amb_p.exists():
            subprocess.run(cmd_base + [str(amb_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assets[amb_name] = amb_p

    print("Audio assets ready:", list(assets.keys()))
    return assets
