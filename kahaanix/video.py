"""FFmpeg video rendering (Lanczos + subtle sharpening for Cloudflare 1024x576 frames), FX loops, Shorts & SRT/ASS."""
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from .config import FPS, HEIGHT, LANGUAGES, WIDTH, EpisodeConfig
from .thumbnails import build_high_ctr_thumbnail, build_short_thumbnail, pick_hud_theme
from .tts import audio_dur

_KX_EXTRA_TAGS_BASE = [
    "emotional story", "moral story", "karma story", "revenge story",
    "family drama", "billionaire story", "secret billionaire", "hidden identity",
    "plot twist", "heart touching story", "inspiring story", "ceo story",
    "boss revenge", "undercover boss", "life lesson", "storytelling",
    "best story", "viral story", "trending story", "drama story",
    "short story", "bedtime story", "audio story", "story", "karma",
    "twist", "drama", "revenge", "billionaire", "ceo", "family", "moral",
    "shorts", "viral", "rich", "poor", "boss",
]
_KX_EXTRA_TAGS_BY_LANG = {
    "hi": ["hindi kahani", "hindi story", "hindi", "kahani", "kahaanix", "kahaanixhindi"],
    "en": ["english story", "english", "storyversex", "storyversex stories", "storytime"],
}


def yt_quoted_len(tags_list: list[str]) -> int:
    if not tags_list:
        return 0
    return sum(len(t) + (2 if " " in t else 0) for t in tags_list) + (len(tags_list) - 1)


def pack_tags(tags: list[str], extras: list[str], limit: int = 490, min_chars: int = 459, lang: str = "") -> str:
    lang_extras = _KX_EXTRA_TAGS_BY_LANG.get(lang, []) + _KX_EXTRA_TAGS_BASE
    banned = set(_KX_EXTRA_TAGS_BY_LANG["en" if lang == "hi" else "hi"]) if lang in ("hi", "en") else set()
    seen, out = set(), []
    for raw in list(tags) + list(extras) + lang_extras:
        t = re.sub(r"[<>]", "", str(raw)).strip().lower()
        if not t or t in seen or t in banned or len(t) > 30:
            continue
        if yt_quoted_len(out + [t]) > limit:
            continue
        seen.add(t)
        out.append(t)
        if yt_quoted_len(out) >= 480:
            break
    if yt_quoted_len(out) < min_chars:
        for raw in sorted(list(extras) + lang_extras, key=len):
            t = re.sub(r"[<>]", "", str(raw)).strip().lower()
            if not t or t in seen or t in banned or len(t) > 30:
                continue
            if yt_quoted_len(out + [t]) <= limit:
                seen.add(t)
                out.append(t)
            if yt_quoted_len(out) >= min_chars:
                break
    return ",".join(out)


def _build_rain_loop(out_mp4: Path, w: int = 1280, h: int = 720, n_frames: int = 90, fps: int = 30) -> Path:
    if out_mp4.exists():
        return out_mp4
    rng = np.random.default_rng(42)
    xs, ys = rng.uniform(0, w, 140), rng.uniform(0, h, 140)
    speeds, lengths = rng.uniform(18, 34, 140), rng.uniform(18, 42, 140)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for i in range(140):
            x1, y1 = int(xs[i]), int(ys[i])
            cv2.line(frame, (x1, y1), (int(xs[i] - lengths[i] * 0.18), int(ys[i] + lengths[i])), (185, 205, 235), 1, cv2.LINE_AA)
            ys[i] = (ys[i] + speeds[i]) % h
            xs[i] = (xs[i] - speeds[i] * 0.18) % w
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    return out_mp4


def _build_embers_loop(out_mp4: Path, w: int = 1280, h: int = 720, n_frames: int = 90, fps: int = 30) -> Path:
    if out_mp4.exists():
        return out_mp4
    rng = np.random.default_rng(99)
    xs, ys = rng.uniform(0, w, 55), rng.uniform(0, h, 55)
    speeds, radii = rng.uniform(1.8, 4.8, 55), rng.integers(2, 5, 55)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for fi in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for i in range(55):
            glow = 0.7 + 0.3 * np.sin(fi * 0.25 + i)
            cv2.circle(frame, (int(xs[i]), int(ys[i])), int(radii[i]), (int(30 * glow), int(125 * glow), int(255 * glow)), -1, cv2.LINE_AA)
            ys[i] = (ys[i] - speeds[i]) % h
            xs[i] = (xs[i] + np.sin(fi * 0.08 + i) * 0.9) % w
        proc.stdin.write(cv2.GaussianBlur(frame, (5, 5), 0).tobytes())
    proc.stdin.close()
    proc.wait()
    return out_mp4


def _act_grade(ch_num: int) -> str:
    # Subtle warm/cool cinematic nudges (<= 0.025) to preserve true blacks and natural skin tones
    grades = [
        "colorbalance=bs=0.018:bm=0.008:rs=-0.008",
        "colorbalance=rs=0.008:gs=0.005:bs=0.015",
        "colorbalance=rs=0.018:gs=0.008:bs=-0.010",
        "colorbalance=rs=0.022:gs=0.005:bs=-0.012",
        "colorbalance=rm=0.012:bs=0.015",
        "colorbalance=rs=0.015:gs=0.004:bs=-0.005",
        "colorbalance=rs=0.012:gs=0.010:bs=-0.008",
        "colorbalance=rs=0.020:gs=0.012:bs=-0.016",
    ]
    return grades[(int(ch_num) - 1) % len(grades)]


def _fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _devanagari_to_hinglish(txt: str) -> str:
    vowels = {"अ":"a","आ":"aa","इ":"i","ई":"ee","उ":"u","ऊ":"oo","ऋ":"ri","ए":"e","ऐ":"ai","ओ":"o","औ":"au","अं":"an","अः":"ah"}
    matras = {"ा":"a","ि":"i","ी":"ee","ु":"u","ू":"oo","ृ":"ri","े":"e","ै":"ai","ो":"o","ौ":"au","ं":"n","ँ":"n","ः":"h","्":""}
    cons = {"क":"k","ख":"kh","ग":"g","घ":"gh","ङ":"n","च":"ch","छ":"chh","ज":"j","झ":"jh","ञ":"n","ट":"t","ठ":"th","ड":"d","ढ":"dh","ण":"n","त":"t","थ":"th","द":"d","ध":"dh","न":"n","प":"p","फ":"ph","ब":"b","भ":"bh","म":"m","य":"y","र":"r","ल":"l","व":"v","श":"sh","ष":"sh","स":"s","ह":"h","क़":"q","ख़":"kh","ग़":"gh","ज़":"z","ड़":"d","ढ़":"dh","फ़":"f"}
    out = []
    n = len(txt)
    i = 0
    while i < n:
        ch = txt[i]
        if i + 1 < n and ch + txt[i + 1] in cons:
            c = cons[ch + txt[i + 1]]
            i += 2
            if i < n and txt[i] in matras:
                out.append(c + matras[txt[i]]); i += 1
            else:
                out.append(c + ("a" if i < n and txt[i] in cons else ""))
        elif ch in cons:
            c = cons[ch]
            i += 1
            if i < n and txt[i] in matras:
                out.append(c + matras[txt[i]]); i += 1
            else:
                out.append(c + ("a" if i < n and txt[i] in cons else ""))
        elif ch in vowels:
            out.append(vowels[ch]); i += 1
        elif ch in matras:
            out.append(matras[ch]); i += 1
        elif ch == "।":
            out.append("."); i += 1
        else:
            out.append(ch); i += 1
    return "".join(out)


def _write_main_srt(selected_scenes: list[dict], durations: dict, lang: str, out_srt: Path, start_offset: float = 0.0) -> None:
    def _srt_ts(sec: float) -> str:
        ms_total = int(round(max(0.0, sec) * 1000))
        hh, rem = divmod(ms_total, 3600000)
        mm, rem = divmod(rem, 60000)
        ss, ms = divmod(rem, 1000)
        return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

    blocks = []
    idx_c = 1
    t = float(start_offset)
    for s in selected_scenes:
        d = durations[s["id"]]
        lines = s.get(f"lines_{lang}") or []
        if lang == "hi":
            parts_txt = [
                (ln.get("text_hinglish") or "").strip() or _devanagari_to_hinglish(ln.get("text", "").strip())
                for ln in lines
                if (ln.get("text_hinglish") or ln.get("text", "")).strip()
            ]
        else:
            parts_txt = [ln.get("text", "").strip() for ln in lines if ln.get("text", "").strip()]
        words = " ".join(parts_txt).split()
        if not words:
            t += d
            continue
        chunks = [" ".join(words[i : i + 10]) for i in range(0, len(words), 10)]
        step = d / max(1, len(chunks))
        for ci, ch in enumerate(chunks):
            st = t + ci * step
            en = min(t + d, st + step)
            blocks.append(f"{idx_c}\n{_srt_ts(st)} --> {_srt_ts(en)}\n{ch}\n")
            idx_c += 1
        t += d
    out_srt.write_text("\n".join(blocks), encoding="utf-8")


def _chunk_words_balanced(words: list[str], max_words: int = 4) -> list[str]:
    n = len(words)
    if n == 0:
        return []
    if n <= max_words:
        return [" ".join(words)]
    num_chunks = (n + max_words - 1) // max_words
    base, rem = divmod(n, num_chunks)
    out, idx = [], 0
    for ci in range(num_chunks):
        sz = base + (1 if ci < rem else 0)
        out.append(" ".join(words[idx : idx + sz]))
        idx += sz
    return out


def _write_short_ass(selected_scenes: list[dict], durations: dict, lang: str, out_ass: Path) -> None:
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: ShortPop,DejaVu Sans,60,&H00FFFFFF,&H0000DCFF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,6,3,2,80,80,440,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    def _ass_ts(sec: float) -> str:
        h, rem = divmod(max(0.0, sec), 3600)
        m, s = divmod(rem, 60)
        return f"{int(h)}:{int(m):02d}:{s:05.2f}"

    hl = {
        "billionaire", "millionaire", "crore", "lakh", "ceo", "boss", "owner",
        "betrayed", "fired", "intern", "karma", "revenge", "secret", "shocked",
        "truth", "exposed", "twist", "company", "rich", "poor", "manager",
        "slap", "divorce", "debt", "empire", "kneel", "trap",
    }
    events = []
    t = 0.0
    for s in selected_scenes:
        d = durations[s["id"]]
        lines = s.get(f"lines_{lang}") or []
        if lang == "hi":
            parts_txt = [
                (ln.get("text_hinglish") or "").strip() or _devanagari_to_hinglish(ln.get("text", "").strip())
                for ln in lines
                if (ln.get("text_hinglish") or ln.get("text", "")).strip()
            ]
        else:
            parts_txt = [ln.get("text", "").strip() for ln in lines if ln.get("text", "").strip()]
        words = " ".join(parts_txt).split()
        if not words:
            t += d
            continue
        chunks = _chunk_words_balanced(words, max_words=4)
        weights = [max(4, len(c)) for c in chunks]
        total_w = float(sum(weights))
        cur_t = t
        for ci, (ch, w_len) in enumerate(zip(chunks, weights)):
            step = d * (w_len / total_w)
            st = cur_t
            en = (t + d) if ci == len(chunks) - 1 else min(t + d, st + step)
            cur_t = en
            parts = []
            for w in ch.replace("{", "(").replace("}", ")").split():
                cw = re.sub(r"[^a-zA-Z0-9$₹]", "", w).lower()
                if cw in hl or any(c.isdigit() for c in w) or "$" in w or "₹" in w:
                    parts.append(r"{\c&H0038DEFF&}" + w + r"{\c&H00FFFFFF&}")
                else:
                    parts.append(w)
            events.append(f"Dialogue: 0,{_ass_ts(st)},{_ass_ts(en)},ShortPop,,0,0,0,,{' '.join(parts)}")
        t += d
    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_all_videos(cfg: EpisodeConfig, script_data: dict, audio_assets: dict) -> None:
    all_scenes = script_data["scenes"]
    v_enc = ["-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p"]
    wm_enabled = os.environ.get("ENABLE_WATERMARK", "false").strip().lower() in ("1", "true", "yes", "on")
    rain_loop = _build_rain_loop(cfg.fx_dir / "rain_loop.mp4")
    embers_loop = _build_embers_loop(cfg.fx_dir / "embers_loop.mp4")
    sharp_filt = ",unsharp=5:5:0.45:3:3:0.0" if cfg.enable_sharp_upsample else ""

    def render_clip(img_path, out_mp4, dur, motion, audio_path, sfx_path, fade_in, fade_out, add_sfx, mood, ch_num, wm_text="KahaaniX", amb_path=None):
        frames = max(1, int(round(dur * FPS)))
        sw, sh = 2560, 1440
        # Anchor zoom/pan near the upper frame (0.12) and keep zoom gentle (<=1.10) so anime heads/eyes stay uncropped
        y_top = "(ih-ih/zoom)*0.12"
        if mood in ("action", "impact", "dramatic") and fade_in:
            z = f"min(1.0+0.10*on/{frames},1.10)"
            x, y = "iw/2-(iw/zoom/2)+if(lt(on,8),sin(on*2.3)*5,0)", f"{y_top}+if(lt(on,8),cos(on*2.1)*3,0)"
        elif motion == "zoom_out":
            z, x, y = f"max(1.09-0.09*on/{frames},1.0)", "iw/2-(iw/zoom/2)", y_top
        elif motion == "pan_left":
            z, x, y = "1.09", f"(iw-iw/zoom)*(1-on/{frames})", f"(ih-ih/zoom)*(0.18-0.08*on/{frames})"
        elif motion == "pan_right":
            z, x, y = "1.09", f"(iw-iw/zoom)*(on/{frames})", f"(ih-ih/zoom)*(0.10+0.08*on/{frames})"
        elif motion == "drift_up":
            z, x, y = f"min(1.03+0.07*on/{frames},1.10)", "iw/2-(iw/zoom/2)", f"(ih-ih/zoom)*(0.55*(1-on/{frames}))"
        elif mood in ("emotional", "tension", "dialogue"):
            # Smooth monotonic push-in anchored near upper third (no breathing wobble, no head chop)
            z = f"min(1.0+0.08*on/{frames},1.08)"
            x, y = "iw/2-(iw/zoom/2)", y_top
        else:
            z, x, y = f"min(1.0+0.09*on/{frames},1.09)", "iw/2-(iw/zoom/2)", y_top

        # Crisp Lanczos upscale + top-biased crop + optional subtle unsharp for Cloudflare 1024x576 frames
        vf_parts = [
            f"[0:v]scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=lanczos,crop={sw}:{sh}:(iw-{sw})/2:(ih-{sh})*0.18{sharp_filt}",
            f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS}",
            f"eq=contrast=1.05:saturation=1.06,{_act_grade(ch_num)},vignette=PI/5.2",
            "noise=alls=2:allf=t",
        ]
        if mood in ("dramatic", "impact", "action") and add_sfx:
            vf_parts.append("eq=brightness='if(lt(t,0.06),0.14,0)':eval=frame")
        wm_font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if wm_enabled and Path(wm_font).exists():
            safe_wm = wm_text.replace("'", "")
            vf_parts.append(
                f"drawtext=fontfile={wm_font}:text='{safe_wm}':fontcolor=white@0.38:fontsize=28:"
                "shadowcolor=black@0.55:shadowx=2:shadowy=2:x=w-tw-34:y=28"
            )
        vf_parts.append("format=yuv420p")
        if fade_in:
            vf_parts.append("fade=t=in:st=0:d=0.28")
        if fade_out:
            vf_parts.append(f"fade=t=out:st={max(0.0, dur - 0.28):.2f}:d=0.28")
        vf = ",".join(vf_parts) + "[vout]"

        ltx_hook_mp4 = cfg.hook_dir / f"{Path(img_path).stem}.mp4"
        use_ltx = ltx_hook_mp4.exists() and ltx_hook_mp4.stat().st_size > 20_000
        fx_file = rain_loop if mood in ("emotional", "tension") else (embers_loop if mood in ("dramatic", "action", "impact", "climax") else None)

        if use_ltx:
            try:
                hook_dur = min(dur, audio_dur(ltx_hook_mp4))
            except Exception:
                hook_dur = min(dur, 3.0)
            rem_dur = max(0.0, dur - hook_dur)
            if rem_dur > 0.25:
                rem_frames = max(1, int(round(rem_dur * FPS)))
                rz = f"min(1.0+0.09*on/{rem_frames},1.09)"
                rx, ry = "iw/2-(iw/zoom/2)", y_top
                inputs = ["-i", str(ltx_hook_mp4), "-i", str(img_path), "-i", str(audio_path)]
                aud_idx, next_idx = 2, 3
                base_vf = (
                    f"[0:v]trim=0:{hook_dur:.3f},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,crop={WIDTH}:{HEIGHT}:(iw-{WIDTH})/2:(ih-{HEIGHT})*0.18,fps={FPS},setsar=1,setpts=PTS-STARTPTS[hv];"
                    f"[1:v]scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=lanczos,crop={sw}:{sh}:(iw-{sw})/2:(ih-{sh})*0.18{sharp_filt},"
                    f"zoompan=z='{rz}':x='{rx}':y='{ry}':d={rem_frames}:s={WIDTH}:{HEIGHT}:fps={FPS},setsar=1,setpts=PTS-STARTPTS[kv];"
                    f"[hv][kv]concat=n=2:v=1:a=0,eq=contrast=1.05:saturation=1.06,{_act_grade(ch_num)},vignette=PI/5.2,noise=alls=2:allf=t,format=yuv420p"
                )
            else:
                inputs = ["-i", str(ltx_hook_mp4), "-i", str(audio_path)]
                aud_idx, next_idx = 1, 2
                base_vf = (
                    f"[0:v]trim=0:{dur:.3f},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,crop={WIDTH}:{HEIGHT}:(iw-{WIDTH})/2:(ih-{HEIGHT})*0.18,fps={FPS},"
                    f"eq=contrast=1.05:saturation=1.06,{_act_grade(ch_num)},vignette=PI/5.2,noise=alls=2:allf=t,format=yuv420p"
                )
            if wm_enabled and Path(wm_font).exists():
                safe_wm = wm_text.replace("'", "")
                base_vf += (
                    f",drawtext=fontfile={wm_font}:text='{safe_wm}':fontcolor=white@0.38:fontsize=28:"
                    "shadowcolor=black@0.55:shadowx=2:shadowy=2:x=w-tw-34:y=28"
                )
            if fade_in:
                base_vf += ",fade=t=in:st=0:d=0.28"
            if fade_out:
                base_vf += f",fade=t=out:st={max(0.0, dur - 0.28):.2f}:d=0.28"
            vf = base_vf + "[vout]"
        else:
            inputs = ["-i", str(img_path), "-i", str(audio_path)]
            aud_idx, next_idx = 1, 2

        vo_fade_out = max(0.0, dur - 0.025)
        vo_chain = (
            f"[{aud_idx}:a]aresample=44100,"
            "highpass=f=75,lowpass=f=14500,"
            "equalizer=f=220:t=q:w=1.0:g=1.8,"
            "equalizer=f=3200:t=q:w=1.5:g=-1.5,"
            "equalizer=f=7500:t=q:w=1.2:g=1.5,"
            "acompressor=threshold=-20dB:ratio=2.2:attack=15:release=180,"
            f"afade=t=in:st=0:d=0.015,afade=t=out:st={vo_fade_out:.3f}:d=0.025,"
            "volume=1.08"
        )
        mix_labels = ["[vo]"]
        af_parts = [f"{vo_chain}[vo]"]
        if add_sfx and sfx_path and Path(sfx_path).exists():
            inputs += ["-i", str(sfx_path)]
            wh_idx = next_idx
            next_idx += 1
            sfx_vol = "0.30" if "impact" in str(sfx_path) else ("0.22" if "ring" in str(sfx_path) else "0.24")
            af_parts.append(f"[{wh_idx}:a]aresample=44100,volume={sfx_vol}[wh]")
            mix_labels.append("[wh]")
        if amb_path and Path(amb_path).exists():
            inputs += ["-stream_loop", "-1", "-i", str(amb_path)]
            amb_idx = next_idx
            next_idx += 1
            amb_vol = "0.055" if "rain" in str(amb_path) else ("0.040" if "crowd" in str(amb_path) else "0.030")
            af_parts.append(f"[{amb_idx}:a]aresample=44100,volume={amb_vol}[amb]")
            mix_labels.append("[amb]")
        if len(mix_labels) > 1:
            af = ";".join(af_parts) + f";{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[aout]"
        else:
            af = f"{vo_chain}[aout]"

        fx_idx = next_idx
        if fx_file is not None and fx_file.exists():
            inputs += ["-stream_loop", "-1", "-i", str(fx_file)]
            vf_fx = vf.replace("[vout]", "[vbase]") + f";[{fx_idx}:v]scale={WIDTH}:{HEIGHT},format=yuv420p[vfx];[vbase][vfx]blend=all_mode=screen:all_opacity=0.11[vout]"
        else:
            vf_fx = vf

        subprocess.run(
            ["ffmpeg", "-y", "-fflags", "+genpts", *inputs, "-filter_complex", f"{vf_fx};{af}", "-map", "[vout]", "-map", "[aout]", "-t", f"{dur:.3f}", *v_enc, "-video_track_timescale", "30000", "-c:a", "aac", "-b:a", "256k", "-ar", "44100", "-ac", "2", "-avoid_negative_ts", "make_zero", str(out_mp4)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def build_continuous_bgm(durations: dict, out_bgm_mp3: Path) -> None:
        blocks = []
        for s in all_scenes:
            mood = s.get("mood", "dramatic")
            if mood not in audio_assets:
                mood = "dramatic"
            d = durations[s["id"]]
            if blocks and blocks[-1][0] == mood:
                blocks[-1][1] += d
            else:
                blocks.append([mood, d])

        seg_files = []
        for bi, (mood, bdur) in enumerate(blocks):
            seg_p = cfg.work_dir / f"bgm_seg_{bi:03d}.mp3"
            fo = max(0.0, bdur - 0.8)
            subprocess.run(
                ["ffmpeg", "-y", "-stream_loop", "-1", "-i", str(audio_assets[mood]), "-t", f"{bdur:.3f}", "-af", f"afade=t=in:st=0:d=0.8,afade=t=out:st={fo:.3f}:d=0.8", "-ar", "44100", "-ac", "2", "-b:a", "192k", str(seg_p)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            seg_files.append(seg_p)

        lst = cfg.work_dir / "bgm_list.txt"
        lst.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_files), encoding="utf-8")
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out_bgm_mp3)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for p in seg_files:
            p.unlink(missing_ok=True)
        lst.unlink(missing_ok=True)

    def _pick_scene_ambience(scene: dict):
        txt = (scene.get("booru_tags", "") + " " + " ".join(l.get("text", "") for l in scene.get("lines_en", []))).lower()
        if any(k in txt for k in ("rain", "storm", "thunder", "drizzle", "umbrella", "monsoon", "wet street")):
            return audio_assets.get("amb_rain")
        if any(k in txt for k in ("auction", "banquet", "gala", "party", "wedding", "crowd", "ballroom", "restaurant", "hall", "guests", "applause")):
            return audio_assets.get("amb_crowd")
        if any(k in txt for k in ("office", "boardroom", "meeting", "mansion", "villa", "corridor", "lobby", "hospital", "room", "interior")):
            return audio_assets.get("amb_room")
        return None

    def _pick_scene_sfx(scene: dict, mood_changed: bool, is_ch_start: bool, idx: int):
        txt = " ".join(l.get("text", "") for l in scene.get("lines_en", [])).lower()
        if any(k in txt for k in ("slap", "slam", "crash", "hit ", "punched", "shattered", "frozen", "dropped")):
            return audio_assets.get("impact")
        if any(k in txt for k in ("phone", "ring", "dial", "call ", "message", "notification")):
            return audio_assets.get("ring")
        if any(k in txt for k in ("heartbeat", "breath", "whisper", "silence", "trembl", "shocked")):
            return audio_assets.get("heartbeat")
        if (is_ch_start and idx > 0) or mood_changed:
            return audio_assets.get("whoosh")
        return None

    def _find_twist_timestamp(durations: dict) -> float:
        twist_kw = ("reveal", "owner", "chairman", "billionaire", "freeze", "bought", "truth", "my company", "sold")
        t_cur = 0.0
        half_idx = len(all_scenes) // 2
        best_ts = -1.0
        for idx, s in enumerate(all_scenes):
            txt = " ".join(l.get("text", "") for l in s.get("lines_en", [])).lower()
            if idx >= half_idx and any(k in txt for k in twist_kw):
                best_ts = t_cur
                break
            t_cur += durations[s["id"]]
        if best_ts < 0 and len(all_scenes) > 4:
            q_idx = int(len(all_scenes) * 0.75)
            best_ts = sum(durations[all_scenes[i]["id"]] for i in range(q_idx))
        return best_ts

    def _pick_smart_short_range(durations: dict, mode: str = "best") -> tuple[int, int]:
        high_kw = (
            "slap", "humiliat", "shock", "owner", "chairman", "billionaire", "crore",
            "lakh", "freeze", "betray", "secret", "reveal", "karma", "sold", "auction",
            "fired", "kneel", "divorce", "debt", "trap", "truth", "boss", "exposed",
            "arrest", "worth", "empire", "system", "power", "destroy", "apolog",
        )
        n_sc = len(all_scenes)
        if mode == "hook":
            start_range = range(0, max(1, int(n_sc * 0.40)))
        elif mode == "twist":
            start_range = range(max(0, int(n_sc * 0.50)), n_sc)
        else:
            start_range = range(0, max(1, n_sc - 1) if n_sc > 4 else n_sc)

        def _scene_score(idx: int) -> float:
            sc = all_scenes[idx]
            lines = sc.get("lines_en", [])
            txt = " ".join(l.get("text", "") for l in lines).lower()
            sc_val = min(8.0, sum(1.8 for k in high_kw if k in txt))
            if sc.get("mood") in ("dramatic", "tension"):
                sc_val += 2.0
            if len(lines) >= 2:
                sc_val += 1.2
            if "?" in txt or "!" in txt:
                sc_val += 0.8
            if n_sc > 4 and idx == n_sc - 1:
                sc_val -= 4.0
            return sc_val

        sc_scores = [_scene_score(i) for i in range(n_sc)]
        best_score = -999.0
        best_range = (start_range.start, min(n_sc - 1, start_range.start))
        for start in start_range:
            total_d = 0.0
            score = 2.0 if sc_scores[start] >= 3.0 else 0.0
            end = start
            while end < n_sc:
                d = durations[all_scenes[end]["id"]]
                if total_d + d > 54.0 and total_d >= 34.0:
                    break
                total_d += d
                score += sc_scores[end]
                if 36.0 <= total_d <= 54.0:
                    pacing_bonus = 1.5 if 40.0 <= total_d <= 48.0 else 0.0
                    if score + pacing_bonus > best_score:
                        best_score = score + pacing_bonus
                        best_range = (start, end)
                end += 1
            if total_d >= 25.0 and best_score < -900.0 and score > best_score:
                best_score = score
                best_range = (start, max(start, end - 1))
        return best_range

    def _pick_best_short_hero(sc_slice: list[dict]) -> Path | None:
        best_p, best_metric = None, -1.0
        for sc in sc_slice:
            cand = cfg.img_dir / f"{sc['id']}.png"
            if not cand.exists():
                continue
            try:
                im = cv2.imread(str(cand))
                if im is None:
                    continue
                small = cv2.resize(im, (320, 180))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                bright = float(gray.mean())
                sat = float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
                # Penalize very dark or blown-out frames; favor sharp vibrant art
                b_pen = 0.4 if (bright < 45 or bright > 215) else 1.0
                metric = (sharp * 0.6 + sat * 2.5) * b_pen
                if metric > best_metric:
                    best_metric = metric
                    best_p = cand
            except Exception:
                continue
        return best_p

    for lang in LANGUAGES:
        t_lang = time.time()
        print(f"\n================ RENDERING {lang.upper()} VIDEO ================", flush=True)
        durations = json.loads((cfg.work_dir / f"durations_{lang}.json").read_text(encoding="utf-8"))
        lang_clip_dir = cfg.clip_dir / lang
        lang_clip_dir.mkdir(parents=True, exist_ok=True)
        meta = script_data[f"meta_{lang}"]
        wm_text = cfg.channel_name if lang == "hi" else "StoryVerseX"

        jobs, chapters, cursor = [], [], 0.0
        for idx, s in enumerate(all_scenes):
            ch_title = s[f"chapter_{lang}"]
            is_ch_start = (idx == 0) or (s["chapter_num"] != all_scenes[idx - 1]["chapter_num"])
            is_ch_end = (idx == len(all_scenes) - 1) or (s["chapter_num"] != all_scenes[idx + 1]["chapter_num"])
            mood_changed = (idx > 0) and (s.get("mood") != all_scenes[idx - 1].get("mood"))
            if is_ch_start:
                chapters.append((cursor, ch_title))
            sfx_p = _pick_scene_sfx(s, mood_changed, is_ch_start, idx)
            amb_p = _pick_scene_ambience(s)
            out_mp4 = lang_clip_dir / f"{idx+1:03d}_{s['id']}.mp4"
            dur = durations[s["id"]]
            wav_p = cfg.audio_dir / lang / f"{s['id']}.wav"
            aud_p = wav_p if wav_p.exists() else (cfg.audio_dir / lang / f"{s['id']}.mp3")
            jobs.append((cfg.img_dir / f"{s['id']}.png", out_mp4, dur, s.get("motion", "zoom_in"), aud_p, sfx_p, is_ch_start, is_ch_end, sfx_p is not None, s.get("mood", "dramatic"), s["chapter_num"], wm_text, amb_p))
            cursor += dur

        done = 0
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(render_clip, *j) for j in jobs]
            for f in as_completed(futs):
                f.result()
                done += 1
                if done == 1 or done % 10 == 0 or done == len(jobs):
                    print(f"  [{lang.upper()}] {done}/{len(jobs)} clips rendered ({(time.time()-t_lang)/60:.1f}m elapsed)", flush=True)

        cold_open_sec = 0.0
        concat_txt = cfg.work_dir / f"concat_{lang}.txt"
        concat_txt.write_text("\n".join(f"file '{Path(j[1]).as_posix()}'" for j in jobs), encoding="utf-8")
        voice_mp4 = cfg.work_dir / f"{cfg.episode_slug}_{lang}_voice.mp4"
        subprocess.run(["ffmpeg", "-y", "-fflags", "+genpts", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", "-avoid_negative_ts", "make_zero", str(voice_mp4)], check=True)

        bgm_full = cfg.work_dir / f"bgm_full_{lang}.mp3"
        build_continuous_bgm(durations, bgm_full)

        twist_ts = _find_twist_timestamp(durations)
        silence_filt = f",volume=enable='between(t,{max(0.0, twist_ts):.2f},{twist_ts+1.5:.2f})':volume=0" if twist_ts > 5.0 else ""
        if silence_filt:
            print(f"  [{lang.upper()}] Dramatic silence drop set at {_fmt_ts(twist_ts)}", flush=True)

        final_mp4 = cfg.out_dir / f"{cfg.episode_slug}_{lang}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-fflags", "+genpts", "-i", str(voice_mp4), "-i", str(bgm_full),
                "-filter_complex", f"[0:a]asetpts=PTS-STARTPTS,asplit=2[vo_sc][vo_mix];[1:a]asetpts=PTS-STARTPTS,lowpass=f=2200,volume=0.13{silence_filt}[bg_raw];[bg_raw][vo_sc]sidechaincompress=threshold=0.04:ratio=6:attack=80:release=450[bg_duck];[vo_mix][bg_duck]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100[aout]",
                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2", "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(final_mp4),
            ],
            check=True,
        )
        voice_mp4.unlink(missing_ok=True)
        bgm_full.unlink(missing_ok=True)
        shutil.rmtree(lang_clip_dir, ignore_errors=True)

        s_i, e_i = _pick_smart_short_range(durations, mode="best")
        st_ts = cold_open_sec + sum(durations[all_scenes[i]["id"]] for i in range(s_i))
        sc_slice = all_scenes[s_i : e_i + 1]
        short_dur = sum(durations[s["id"]] for s in sc_slice)
        print(f"  [{lang.upper()}] Best Short: scenes {s_i+1}-{e_i+1} ({short_dur:.1f}s @ {_fmt_ts(st_ts)})", flush=True)
        s_ass = cfg.card_dir / f"short_{lang}_best.ass"
        _write_short_ass(sc_slice, durations, lang, s_ass)
        a_esc = s_ass.as_posix().replace(":", "\\:")
        badge_vf = ""
        bfont = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if Path(bfont).exists():
            btxt = "END TAK DEKHO" if lang == "hi" else "WAIT FOR THE TWIST"
            badge_vf = (
                f",drawbox=x=(w-620)/2:y=240:w=620:h=94:color=#0B1A30@0.90:t=fill:enable='between(t,0,3.2)'"
                f",drawbox=x=(w-620)/2:y=240:w=620:h=94:color=#FFC83D@1.0:t=4:enable='between(t,0,3.2)'"
                f",drawtext=fontfile={bfont}:text='{btxt}':fontcolor=#FFE850:fontsize=46:"
                f"shadowcolor=black@0.8:shadowx=2:shadowy=2:x=(w-tw)/2:y=264:enable='between(t,0,3.2)'"
            )
        fade_out_st = max(0.2, short_dur - 0.40)
        svf = (
            "[0:v]split=2[bg][fg];"
            "[bg]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=16:4,eq=brightness=-0.22:saturation=0.95,scale=1080:1920[bgb];"
            "[fg]scale=-2:700:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:700[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,ass='{a_esc}'{badge_vf},fade=t=in:st=0:d=0.15,fade=t=out:st={fade_out_st:.2f}:d=0.40,format=yuv420p"
        )
        saf = f"afade=t=in:st=0:d=0.15,afade=t=out:st={fade_out_st:.2f}:d=0.40,loudnorm=I=-14:TP=-1.0:LRA=9,aresample=44100"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{st_ts:.2f}", "-i", str(final_mp4), "-t", f"{short_dur:.2f}", "-filter_complex", svf, *v_enc, "-af", saf, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(cfg.out_dir / f"{cfg.episode_slug}_{lang}_short.mp4")],
            check=True,
        )
        print(f"  [{lang.upper()}] Rendered 1 Best Short: {short_dur:.1f}s", flush=True)

        _write_main_srt(all_scenes, durations, lang, cfg.out_dir / f"subtitles_{lang}.srt", start_offset=cold_open_sec)

        from .image_qa import pick_best_clean_image

        tc_meta = meta["thumbnail"]
        prim_theme = pick_hud_theme(f"{meta.get('title', '')} {tc_meta['top_text']} {tc_meta['bottom_text']}")
        alt_theme_map = {"cyan": "gold", "gold": "crimson", "crimson": "cyan"}
        alt_theme = alt_theme_map.get(prim_theme, "gold")
        build_high_ctr_thumbnail(cfg.img_dir, meta, all_scenes, cfg.out_dir / f"thumbnail_{lang}.jpg", theme_override=prim_theme)

        # Genuine A/B Variant B: distinct hero scene image + distinct hook copy + alternate theme
        alt_hero, _ = pick_best_clean_image(
            [cfg.img_dir / f"{sc['id']}.png" for sc in all_scenes[1:-1]],
            exclude={cfg.img_dir / "thumbnail_bg.png"},
        )
        alt_top = str(tc_meta.get("alt_top_text") or "").strip()
        alt_bot = str(tc_meta.get("alt_bottom_text") or "").strip()
        if not alt_top or alt_top.upper() == tc_meta["top_text"].upper().strip():
            alt_top = "ASLI RAAZ KHULA" if lang == "hi" else "THE REAL TRUTH"
        if not alt_bot or alt_bot.upper() == tc_meta["bottom_text"].upper().strip():
            alt_bot = tc_meta["bottom_text"]
        build_high_ctr_thumbnail(
            cfg.img_dir, meta, all_scenes, cfg.out_dir / f"thumbnail_{lang}_b.jpg",
            theme_override=alt_theme,
            hero_override=alt_hero,
            top_override=alt_top,
            bot_override=alt_bot,
        )

        best_short_hero = _pick_best_short_hero(sc_slice)
        build_short_thumbnail(cfg.img_dir, meta, cfg.out_dir / f"thumbnail_{lang}_short.jpg", hero_override=best_short_hero)

        ch_txt = "\n".join(f"{_fmt_ts(ts)} {nm}" for ts, nm in chapters)
        brand_name = "KahaaniX" if lang == "hi" else "StoryVerseX"
        brand_tag = "kahaanix" if lang == "hi" else "storyversex"
        main_tags_str = pack_tags(
            meta.get("tags", []),
            ["hindi story" if lang == "hi" else "english story", "emotional story", "family betrayal", "hidden identity", "karma story", "plot twist", brand_tag],
            490,
            lang=lang,
        )
        clean_main = [re.sub(r"[^a-z0-9]", "", x.strip().lower()) for x in main_tags_str.split(",") if x.strip()]
        main_hashtags = " ".join(" ".join(f"#{t}" for t in clean_main if t)[:240].split()[:10])
        title_b_line = f"ALT TITLE:\n{meta['title_b']}\n\n" if meta.get("title_b") else ""
        meta_txt = (
            f"TITLE:\n{meta['title']}\n\n"
            f"{title_b_line}"
            f"DESCRIPTION:\n{meta['description']}\n\n"
            f"Disclaimer: This is an original AI-generated fictional story created for entertainment.\n\n"
            f"{main_hashtags}\n\n"
            f"CHAPTERS:\n{ch_txt}\n\n"
            f"TAGS:\n{main_tags_str}\n\n"
            f"PINNED COMMENT:\n" + ("Aapki nazar mein kya is kahani ka faisla bilkul sahi tha? Comment mein apni raay zaroor batayein! 👇" if lang == "hi" else "Do you think the ending was fair, or should they have forgiven their family? Tell us in the comments! 👇") + "\n"
        )
        (cfg.out_dir / f"youtube_meta_{lang}.txt").write_text(meta_txt, encoding="utf-8")

        sh_meta = meta.get("shorts", {})
        raw_sh_title = re.sub(r"\s*#shorts\s*$", "", str(sh_meta.get("title") or meta["title"]), flags=re.IGNORECASE).strip()
        raw_sh_title = raw_sh_title if len(raw_sh_title) <= 84 else raw_sh_title[:84].rsplit(" ", 1)[0]
        sh_title = re.sub(r"[\s\|\-—:,]+$", "", raw_sh_title) + " #shorts"
        sh_desc = sh_meta.get("description", f"{meta['description']}\n\nWatch the full episode on {brand_name}! #shorts")
        sh_tags_str = pack_tags(
            sh_meta.get("tags", meta.get("tags", [])[:10] + ["shorts"]),
            ["shorts", "youtube shorts", "emotional story", "family betrayal", "plot twist", "karma story", brand_tag],
            490,
            lang=lang,
        )
        clean_sh = [re.sub(r"[^a-z0-9]", "", x.strip().lower()) for x in sh_tags_str.split(",") if x.strip()]
        sh_hashtags = " ".join(" ".join(f"#{t}" for t in clean_sh if t)[:240].split()[:10])
        shorts_meta_txt = (
            f"SHORTS TITLE:\n{sh_title}\n\n"
            f"SHORTS DESCRIPTION:\n{sh_desc}\n\n"
            f"Disclaimer: This is an original AI-generated fictional story created for entertainment.\n\n"
            f"{sh_hashtags}\n\n"
            f"SHORTS TAGS:\n{sh_tags_str}\n\n"
            f"PINNED COMMENT:\n" + ("Poori kahani dekhne ke liye neeche Related Video link par tap karein! 👇" if lang == "hi" else "Tap the Related Video link below to watch the full story! 👇") + "\n"
        )
        (cfg.out_dir / f"youtube_shorts_meta_{lang}.txt").write_text(shorts_meta_txt, encoding="utf-8")
        print(f"[{lang.upper()}] DONE -> {final_mp4.name} ({cursor/60:.1f} min | Best Short: {short_dur:.1f}s)", flush=True)
