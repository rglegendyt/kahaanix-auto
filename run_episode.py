#!/usr/bin/env python3
"""
KahaaniX Pro v7 — No-GPU GitHub Actions Edition
Converts your STORY_IDEA into:
  - Full bilingual (Hindi Devanagari + English) script via Gemini API
  - Mood-matched copyright-free BGM via Jamendo API (or local ambient pads) + cached across runs
  - 16:9 anime/manhwa scene images + hero thumbnail via Cloudflare Workers AI (free tier)
  - Optional remote HF ZeroGPU LTX-Video cold-open hook (scenes 1-2)
  - Multi-voice TTS via free online edge-tts
  - 1080p videos (HI + EN), 9:16 Shorts (HI + EN), high-CTR thumbnails, SEO metadata
  - YouTube auto-upload for all 4 videos (skipped safely if YT tokens aren't set)

NOTE: STORY_IDEA is provided by you (via GitHub Actions input or env var).
Gemini auto-writes the FULL script from that idea; it does NOT auto-invent ideas.
"""

import asyncio
import base64
import io
import json
import os
import random
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import edge_tts
import numpy as np
import requests
from google import genai
from google.auth.transport.requests import Request
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


# ==============================================================================
# 1. CONFIGURATION (reads from environment / GitHub Actions inputs)
# ==============================================================================
def env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def get_secret(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


CHANNEL_NAME = get_secret("CHANNEL_NAME", "KahaaniX")
QUEUE_FILE = Path.cwd() / "ideas_queue.json"
HISTORY_FILE = Path.cwd() / "history.json"
MANUAL_SLUG = get_secret("EPISODE_SLUG", "")
MANUAL_IDEA = get_secret("STORY_IDEA", "")
EPISODE_SLUG = re.sub(r"[^a-zA-Z0-9_-]", "_", MANUAL_SLUG or "ep_auto")
STORY_IDEA = MANUAL_IDEA
IDEA_SOURCE = "manual" if MANUAL_IDEA else ""
LANGUAGES = ["hi", "en"]
UPLOAD_PRIVACY = get_secret("UPLOAD_PRIVACY", "public")  # private | unlisted | public

TARGET_MINUTES = max(3, int(get_secret("TARGET_MINUTES", "15")))
_total_scenes = max(8, int(round(TARGET_MINUTES * 5.0)))
CHAPTERS = 4 if TARGET_MINUTES <= 15 else (6 if TARGET_MINUTES <= 25 else (8 if TARGET_MINUTES <= 45 else 10))
SCENES_PER_CHAPTER = max(2, round(_total_scenes / CHAPTERS))

IMAGE_PROVIDER = get_secret("IMAGE_PROVIDER", "cloudflare").lower()  # cloudflare | hf_space
CF_MODEL = get_secret("CF_MODEL", "@cf/black-forest-labs/flux-1-schnell")
IMG_WIDTH = int(get_secret("IMG_WIDTH", "1024"))
IMG_HEIGHT = int(get_secret("IMG_HEIGHT", "576"))
IMG_STEPS = int(get_secret("IMG_STEPS", "4"))

BGM_PROVIDER = get_secret("BGM_PROVIDER", "jamendo").lower()  # jamendo | ambient
ENABLE_AI_HOOK = env_bool("ENABLE_AI_HOOK", True)

GEMINI_MODEL = get_secret("GEMINI_MODEL", "gemini-3.8-flash")
_fb_env = get_secret("GEMINI_FALLBACK_MODELS", "")
FALLBACK_MODELS = (
    [m.strip() for m in _fb_env.split(",") if m.strip()]
    if _fb_env
    else [
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
)

VOICE_MAPS = {
    "hi": {
        "narrator": ("hi-IN-MadhurNeural", "+2%", "+0Hz"),
        "male_lead": ("hi-IN-MadhurNeural", "+1%", "-1Hz"),
        "villain": ("hi-IN-MadhurNeural", "+4%", "+1Hz"),
        "father": ("hi-IN-MadhurNeural", "-2%", "-2Hz"),
        "female": ("hi-IN-SwaraNeural", "+1%", "+0Hz"),
    },
    "en": {
        "narrator": ("en-US-AndrewNeural", "+1%", "+0Hz"),
        "male_lead": ("en-US-GuyNeural", "+1%", "-1Hz"),
        "villain": ("en-US-ChristopherNeural", "+3%", "+1Hz"),
        "father": ("en-US-RogerNeural", "-2%", "-2Hz"),
        "female": ("en-US-AriaNeural", "+1%", "+0Hz"),
    },
}

STYLE_TAGS = (
    "korean manhwa style webtoon illustration, masterpiece, best quality, "
    "cinematic dramatic lighting, sharp clean lineart, rich vibrant colors, "
    "detailed modern luxury city background, 16:9 widescreen, no text, no speech bubbles"
)

WIDTH, HEIGHT, FPS = 1920, 1080, 30

WORK_DIR = Path.cwd() / "episodes" / EPISODE_SLUG
IMG_DIR = WORK_DIR / "images"
AUDIO_DIR = WORK_DIR / "audio"
CLIP_DIR = WORK_DIR / "clips"
BGM_DIR = Path.cwd() / "bgm_cache"
HOOK_DIR = WORK_DIR / "ai_hook"
FX_DIR = WORK_DIR / "fx_loops"
CARD_DIR = WORK_DIR / "cards"
OUT_DIR = WORK_DIR / "output"

def _init_dirs():
    global WORK_DIR, IMG_DIR, AUDIO_DIR, CLIP_DIR, HOOK_DIR, FX_DIR, CARD_DIR, OUT_DIR
    WORK_DIR = Path.cwd() / "episodes" / EPISODE_SLUG
    IMG_DIR = WORK_DIR / "images"
    AUDIO_DIR = WORK_DIR / "audio"
    CLIP_DIR = WORK_DIR / "clips"
    HOOK_DIR = WORK_DIR / "ai_hook"
    FX_DIR = WORK_DIR / "fx_loops"
    CARD_DIR = WORK_DIR / "cards"
    OUT_DIR = WORK_DIR / "output"
    for d in (IMG_DIR, AUDIO_DIR, CLIP_DIR, BGM_DIR, HOOK_DIR, FX_DIR, CARD_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for lang in LANGUAGES:
        (AUDIO_DIR / lang).mkdir(parents=True, exist_ok=True)
        (CLIP_DIR / lang).mkdir(parents=True, exist_ok=True)


def _load_history() -> dict:
    if HISTORY_FILE.exists():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("last_episode", 5)
                data.setdefault("used_ideas", [])
                return data
        except Exception:
            pass
    return {"last_episode": 5, "used_ideas": []}


_IDEA_ARCHETYPES = [
    ("driver", "personal chauffeur or cab driver"),
    ("nurse", "humble hospital nurse or ward assistant"),
    ("teacher", "quiet small-town school teacher"),
    ("tailor", "struggling master tailor or boutique worker"),
    ("mechanic", "grease-stained garage mechanic"),
    ("librarian", "soft-spoken archivist or librarian"),
    ("janitor", "night-shift corporate cleaner"),
    ("waiter", "part-time banquet waiter"),
    ("farmer", "simple farmer's son visiting the big city"),
    ("accountant", "underpaid junior clerk or bookkeeper"),
    ("carpenter", "traditional woodworker or craftsman"),
    ("watchmaker", "quiet antique watch repairman"),
]

_IDEA_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "their", "then",
    "next", "day", "who", "his", "her", "him", "she", "they", "them", "was", "are",
    "out", "own", "owns", "owner", "secret", "secretly", "returns", "turns", "later",
    "years", "humiliated", "mocked", "fired", "poor", "rich", "family", "billionaire",
    "company", "chain", "unaware", "everyone", "after", "when", "until", "becomes",
}


def _idea_jaccard(a: str, b: str) -> float:
    ta = {w for w in re.findall(r"[a-z]+", a.lower()) if len(w) >= 4 and w not in _IDEA_STOPWORDS}
    tb = {w for w in re.findall(r"[a-z]+", b.lower()) if len(w) >= 4 and w not in _IDEA_STOPWORDS}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _auto_generate_idea(history: dict) -> tuple[str, str]:
    api_keys = [(k, get_secret(k)) for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2") if get_secret(k)]
    assert api_keys, "GEMINI_API_KEY secret is required to auto-generate a new story idea!"
    next_num = int(history.get("last_episode", 5)) + 1
    used_ideas = history.get("used_ideas", [])
    recent_text = " ".join(used_ideas[-8:]).lower()
    fresh_roles = [desc for kw, desc in _IDEA_ARCHETYPES if kw not in recent_text]
    chosen_role = random.choice(fresh_roles or [desc for _, desc in _IDEA_ARCHETYPES])
    used_list = "\n".join(f"- {x}" for x in used_ideas[-25:]) or "- (none)"
    extra_warn = ""

    def _build_prompt(warn: str) -> str:
        return f"""
You are a viral YouTube storytelling strategist for KahaaniX (emotional Indian/global drama, hidden identity, billionaire comeback, instant karma).
Invent ONE brand-new, ultra-gripping story idea using this EXACT formula:
[Underestimated Role] + [Public Humiliation / Betrayal] + [Time Jump or Next Day] + [Secret High-Status Reveal + Karma]

Protagonist trope to use this time (for plot variety): {chosen_role}
{warn}
Do NOT repeat or closely resemble any of these already-used ideas:
{used_list}

Return ONLY valid JSON:
{{
  "slug_suffix": "two_or_three_short_lowercase_words_with_underscores",
  "idea": "One crisp, punchy sentence describing the full hook, humiliation, twist, and karma reveal."
}}
"""
    last_err = None
    models_to_try = [GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_MODEL]
    dead_models = set()
    model_503_hits: dict[str, int] = {}
    max_rounds = 6
    dup_retries = 0
    for round_idx in range(1, max_rounds + 1):
        live_models = sorted(
            [m for m in models_to_try if m not in dead_models],
            key=lambda m: (model_503_hits.get(m, 0) >= 2, model_503_hits.get(m, 0)),
        )
        if not live_models:
            break
        for model_name in live_models:
            for _, key in api_keys:
                try:
                    client = genai.Client(api_key=key)
                    r = client.models.generate_content(
                        model=model_name,
                        contents=_build_prompt(extra_warn),
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.95),
                    )
                    model_503_hits[model_name] = 0
                    data = _extract_json(r.text)
                    cand_idea = data["idea"].strip()
                    max_sim = max((_idea_jaccard(cand_idea, u) for u in used_ideas[-25:]), default=0.0)
                    if max_sim >= 0.38 and dup_retries < 3:
                        dup_retries += 1
                        print(f"  [Auto-Idea] Too similar (Jaccard={max_sim:.2f}), retrying with fresh angle ({dup_retries}/3)...", flush=True)
                        extra_warn = f"IMPORTANT: Previous draft was too similar to an existing plot ({cand_idea[:80]}). Pick a completely different setting and betrayal!\n"
                        continue
                    suffix = re.sub(r"[^a-z0-9_]", "_", data["slug_suffix"].strip().lower()).strip("_")[:24] or "auto_story"
                    return f"ep{next_num:02d}_{suffix}", cand_idea
                except Exception as e:
                    last_err = e
                    err_str = str(e)
                    if "404" in err_str or "NOT_FOUND" in err_str:
                        print(f"  [Auto-Idea] Dropping unavailable model {model_name} (404)", flush=True)
                        dead_models.add(model_name)
                        break
                    if any(k in err_str for k in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "429", "RESOURCE_EXHAUSTED")):
                        model_503_hits[model_name] = model_503_hits.get(model_name, 0) + 1
                        break
                    time.sleep(2)
        if round_idx < max_rounds and any(m not in dead_models for m in models_to_try):
            base = min(40, 8 * (2 ** (round_idx - 1)))
            wait = base + random.uniform(0, 5)
            print(f"  [Auto-Idea] All live Gemini models busy (round {round_idx}/{max_rounds}) — waiting {wait:.1f}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Auto idea generation failed: {last_err}")


def resolve_episode():
    global EPISODE_SLUG, STORY_IDEA, IDEA_SOURCE
    history = _load_history()
    if MANUAL_IDEA:
        IDEA_SOURCE = "manual"
        EPISODE_SLUG = re.sub(r"[^a-zA-Z0-9_-]", "_", MANUAL_SLUG or f"ep{int(history['last_episode'])+1:02d}_custom")
        STORY_IDEA = MANUAL_IDEA
        print(f"[IDEA] Using manual override -> {EPISODE_SLUG}")
    elif QUEUE_FILE.exists():
        queue = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
        if isinstance(queue, list) and len(queue) > 0:
            item = queue[0]
            IDEA_SOURCE = "queue"
            EPISODE_SLUG = re.sub(r"[^a-zA-Z0-9_-]", "_", item.get("slug") or f"ep{int(history['last_episode'])+1:02d}_queued")
            STORY_IDEA = item["idea"].strip()
            print(f"[IDEA] Popped from ideas_queue.json ({len(queue)} remaining before delete) -> {EPISODE_SLUG}")
        else:
            IDEA_SOURCE = "auto"
            EPISODE_SLUG, STORY_IDEA = _auto_generate_idea(history)
            print(f"[IDEA] Queue empty — Gemini auto-generated -> {EPISODE_SLUG}")
    else:
        IDEA_SOURCE = "auto"
        EPISODE_SLUG, STORY_IDEA = _auto_generate_idea(history)
        print(f"[IDEA] No queue file — Gemini auto-generated -> {EPISODE_SLUG}")

    _init_dirs()
    print(f"=== {CHANNEL_NAME} | {EPISODE_SLUG} | source={IDEA_SOURCE} ===")
    print(f"Idea: {STORY_IDEA}")
    print(f"Target: ~{TARGET_MINUTES} min -> {CHAPTERS} chapters x {SCENES_PER_CHAPTER} scenes = {CHAPTERS * SCENES_PER_CHAPTER} scenes (+1 thumbnail)")
    print(f"Providers: image={IMAGE_PROVIDER}, bgm={BGM_PROVIDER}, ai_hook={ENABLE_AI_HOOK}, privacy={UPLOAD_PRIVACY}")


def mark_episode_done():
    # 1) Delete completed idea from ideas_queue.json if it came from the queue
    if IDEA_SOURCE == "queue" and QUEUE_FILE.exists():
        try:
            queue = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
            new_queue = [q for q in queue if q.get("idea", "").strip() != STORY_IDEA.strip()]
            QUEUE_FILE.write_text(json.dumps(new_queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[QUEUE] Deleted completed idea ({EPISODE_SLUG}). Remaining in queue: {len(new_queue)}")
        except Exception as e:
            print(f"[QUEUE warning] Could not delete from queue: {e}")

    # 2) Record in history.json so auto-generator never repeats it
    history = _load_history()
    m = re.match(r"ep(\d+)", EPISODE_SLUG)
    if m:
        history["last_episode"] = max(int(history.get("last_episode", 5)), int(m.group(1)))
    else:
        history["last_episode"] = int(history.get("last_episode", 5)) + 1
    if STORY_IDEA not in history["used_ideas"]:
        history["used_ideas"].append(STORY_IDEA)
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[HISTORY] Saved {EPISODE_SLUG} (last_episode={history['last_episode']}, total_used={len(history['used_ideas'])})")


_init_dirs()


# ==============================================================================
# 2. SCRIPT GENERATION FROM YOUR STORY_IDEA (GEMINI API)
# ==============================================================================
def _extract_json(text: str):
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    raw = m.group(1).strip() if m else cleaned
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: extract first top-level JSON object or array
        start_obj, start_arr = raw.find("{"), raw.find("[")
        if start_obj == -1 and start_arr == -1:
            raise
        if start_arr != -1 and (start_obj == -1 or start_arr < start_obj):
            end = raw.rfind("]")
            return json.loads(raw[start_arr : end + 1])
        end = raw.rfind("}")
        return json.loads(raw[start_obj : end + 1])


def _load_shared_winning_trends() -> str:
    try:
        local_p = Path("winning_trends.json")
        if local_p.exists():
            doc = json.loads(local_p.read_text(encoding="utf-8"))
        else:
            import urllib.request as _ur
            url = "https://raw.githubusercontent.com/rglegendyt/manhwa-automator/main/winning_trends.json"
            doc = json.loads(_ur.urlopen(url, timeout=8).read().decode("utf-8"))
        fallback = doc.get("winning_keywords", [])
        hi_kws = [str(k).strip() for k in (doc.get("winning_keywords_hi") or fallback) if str(k).strip()][:5]
        en_kws = [str(k).strip() for k in (doc.get("winning_keywords_en") or fallback) if str(k).strip()][:5]
        if (hi_kws or en_kws) and random.random() < 0.65:
            parts = []
            if hi_kws:
                parts.append(f"Hindi (meta_hi/lines_hi) winning themes: {', '.join(hi_kws)}")
            if en_kws:
                parts.append(f"English (meta_en/lines_en) winning themes: {', '.join(en_kws)}")
            return "\nAudience watch-time data — " + "; ".join(parts) + ". Keep Hindi words strictly inside Hindi fields and pure English inside English fields!\n"
    except Exception:
        pass
    return ""


def generate_script() -> dict:
    script_path = WORK_DIR / "script.json"
    if script_path.exists() and script_path.stat().st_size > 500:
        print(f"Loaded cached script: {script_path}")
        return json.loads(script_path.read_text(encoding="utf-8"))

    api_keys = [(k, get_secret(k)) for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2") if get_secret(k)]
    assert api_keys, "GEMINI_API_KEY secret is required!"
    clients = [(name, genai.Client(api_key=key)) for name, key in api_keys]
    key_idx = 0

    dead_models = set()
    model_503_hits: dict[str, int] = {}

    def gen_json(prompt: str, retries_per_key: int = 2, max_rounds: int = 6):
        nonlocal key_idx
        last_err = None
        models_to_try = [GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_MODEL]
        for round_idx in range(1, max_rounds + 1):
            # Move repeatedly-503 Gemini models behind healthier ones (stays strictly Gemini-only!)
            live_models = sorted(
                [m for m in models_to_try if m not in dead_models],
                key=lambda m: (model_503_hits.get(m, 0) >= 2, model_503_hits.get(m, 0)),
            )
            if not live_models:
                break
            for model_name in live_models:
                total_attempts = len(clients) * retries_per_key
                for attempt in range(1, total_attempts + 1):
                    name, client = clients[key_idx % len(clients)]
                    try:
                        r = client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.8,
                            ),
                        )
                        model_503_hits[model_name] = 0
                        return _extract_json(r.text)
                    except Exception as e:
                        last_err = e
                        print(f"  [R{round_idx}/{max_rounds} | {name} | {model_name}] attempt {attempt}/{total_attempts} failed: {e}", flush=True)
                        key_idx = (key_idx + 1) % len(clients)
                        err_str = str(e)
                        if "404" in err_str or "NOT_FOUND" in err_str:
                            print(f"  [Gemini] Dropping unavailable model {model_name} (404) for rest of run.", flush=True)
                            dead_models.add(model_name)
                            break
                        if any(k in err_str for k in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "429", "RESOURCE_EXHAUSTED")):
                            model_503_hits[model_name] = model_503_hits.get(model_name, 0) + 1
                            if model_503_hits[model_name] == 2:
                                print(f"  [Gemini] Deprioritizing busy model {model_name} behind faster Gemini fallbacks.", flush=True)
                            break
                        time.sleep(2)
            if round_idx < max_rounds and any(m not in dead_models for m in models_to_try):
                base = min(40, 8 * (2 ** (round_idx - 1)))
                wait = base + random.uniform(0, 5)
                print(f"  [Gemini] All live models busy (round {round_idx}/{max_rounds}) — backing off {wait:.1f}s (exp+jitter)...", flush=True)
                time.sleep(wait)
        raise RuntimeError(f"Gemini JSON generation failed on all keys/models: {last_err}")

    trends_hint = _load_shared_winning_trends()
    plan_prompt = f'''
You are a viral YouTube storytelling writer and packaging strategist (emotional family betrayal, hidden identity, billionaire comeback, karma payoff).
Create a complete bilingual (Hinglish + English) blueprint for: "{STORY_IDEA}"{trends_hint}
Return ONLY valid JSON:
{{
  "meta_hi": {{
    "title": "Curiosity-gap Hinglish title in Roman script (max 70 chars)",
    "title_candidates": ["Option 1 (<=70 chars)", "Option 2 (<=70 chars)", "Option 3 (<=70 chars)"],
    "description": "3-line gripping Hinglish description in Roman script with question CTA",
    "tags": ["15 lowercase Hinglish/Hindi search tags"],
    "thumbnail": {{
      "top_text": "SHORT PUNCHY HOOK IN ROMAN HINGLISH (MAX 3 WORDS)",
      "bottom_text": "SHOCKING PAYOFF IN ROMAN HINGLISH (MAX 4 WORDS)"
    }},
    "shorts": {{
      "title": "Viral Hinglish Shorts title under 65 chars ending with #shorts",
      "description": "2-line cliffhanger Hinglish teaser telling viewers to watch the full video on the channel + 5 hashtags including #shorts #hindistory #manhwa",
      "tags": ["12 lowercase Hinglish shorts tags including shorts"],
      "thumb_top": "MAX 3 WORDS IN ROMAN HINGLISH",
      "thumb_bottom": "MAX 3 WORDS IN ROMAN HINGLISH"
    }}
  }},
  "meta_en": {{
    "title": "Curiosity-gap English title (max 70 chars, USD/$ ONLY — NO ₹, Rs, lakh, or crore)",
    "title_candidates": ["Option 1 (<=70 chars, USD/$ only)", "Option 2 (<=70 chars, USD/$ only)", "Option 3 (<=70 chars, USD/$ only)"],
    "description": "3-line gripping English description with question CTA (USD/$ ONLY — NO ₹, Rs, lakh, or crore)",
    "tags": ["15 lowercase English search tags"],
    "thumbnail": {{
      "top_text": "SHORT PUNCHY HOOK IN ENGLISH (MAX 3 WORDS)",
      "bottom_text": "SHOCKING PAYOFF IN ENGLISH (MAX 4 WORDS)"
    }},
    "shorts": {{
      "title": "Viral English Shorts title under 65 chars ending with #shorts",
      "description": "2-line cliffhanger English teaser telling viewers to watch the full story on the channel + 5 hashtags including #shorts #storytime #manhwa",
      "tags": ["12 lowercase English shorts tags including shorts"],
      "thumb_top": "MAX 3 WORDS IN ENGLISH",
      "thumb_bottom": "MAX 3 WORDS IN ENGLISH"
    }}
  }},
  "company_name_hi": "One locked fictional Indian conglomerate name (e.g., Rathore Group)",
  "company_name_en": "One locked fictional Western/global conglomerate name (e.g., Sterling Holdings)",
  "character_names_hi": {{
    "male_lead": "One realistic Indian male name (e.g., Aarav)",
    "female": "One realistic Indian female name (e.g., Priya)",
    "villain": "One realistic Indian male villain name (e.g., Vikram)",
    "father": "One realistic older Indian male name (e.g., Rajesh)"
  }},
  "character_names_en": {{
    "male_lead": "One realistic English/Western male name (e.g., Ethan Vance)",
    "female": "One realistic English/Western female name (e.g., Clara Hayes)",
    "villain": "One realistic English/Western male villain name (e.g., Marcus Thorne)",
    "father": "One realistic older English/Western male name (e.g., Arthur Vance)"
  }},
  "setting_hi": "Realistic Indian city/mansion name (e.g., Mumbai, Gulmohar Villa)",
  "setting_en": "Realistic Western/global city/estate name (e.g., New York, Rosewood Estate)",
  "thumbnail_booru_tags": "Write a vivid 16:9 anime/manhwa thumbnail prompt tailored specifically to STORY_IDEA: intense close-up portrait of the calm powerful protagonist positioned on the LEFT third looking sharply at camera in dramatic rim lighting, atmospheric story-matching background (stormy luxury skyline, mansion, gala, hospital or hotel) stretching across the RIGHT two-thirds with clean open darker space in the bottom-right corner for a title box, zero text, no speech bubbles",
  "character_tags": {{
    "male_lead": "1boy, solo, handsome young man, neat black hair, sharp dark eyes, charcoal three-piece suit, burgundy tie",
    "female": "1girl, solo, beautiful young woman, long wavy dark hair, emerald evening dress, expressive eyes",
    "villain": "1boy, solo, arrogant rich young man, slicked back hair, wine red suit, smug smirk",
    "father": "1man, solo, middle-aged businessman, greying hair, square glasses, formal suit"
  }},
  "chapters": [{{"number": 1, "title_hi": "Chapter 1: ...", "title_en": "Chapter 1: ...", "beats": "Detailed beats + mini-cliffhanger"}}]
}}
Exactly {CHAPTERS} chapters. Make Chapter 1 start with a 15-second cold-open flash-forward hook!
'''
    plan = gen_json(plan_prompt)

    def _pick_best_title(meta_obj: dict, lang: str) -> str:
        cands = []
        raw_list = meta_obj.get("title_candidates") or []
        for t in list(raw_list) + [meta_obj.get("title", "")]:
            ts = " ".join(str(t).strip().split())
            if ts and ts not in cands:
                cands.append(ts)
        if not cands:
            return meta_obj.get("title", "")
        power_hi = ("saal", "maalik", "raaz", "crore", "lakh", "nikala", "badla", "karma", "shocked", "owner", "chairman", "billionaire", "secret", "revealed", "auction", "fired", "betray", "bought", "return", "haveli", "bungalow", "bhikari", "baap")
        power_en = ("owner", "chairman", "billionaire", "secret", "revealed", "karma", "shocked", "fired", "abandoned", "bought", "empire", "betray", "auction", "years", "later", "returns", "truth", "million", "revenge", "humiliat")
        kw_list = power_hi if lang == "hi" else power_en

        def _score(title: str) -> float:
            tl = title.lower()
            sc = 0.0
            n = len(title)
            if 38 <= n <= 70:
                sc += 4.0
            elif n <= 70:
                sc += 2.5
            else:
                sc -= (n - 70) * 0.25
            if re.search(r"\d", title):
                sc += 2.0
            if "?" in title or "!" in title:
                sc += 1.5
            if ":" in title or "," in title or "—" in title or "-" in title:
                sc += 1.0
            sc += sum(1.2 for kw in kw_list if kw in tl)
            if lang == "en" and any(bad in tl for bad in ("₹", "lakh", "crore", "rs.")):
                sc -= 10.0
            return sc

        ranked = sorted(cands, key=_score, reverse=True)
        winner = ranked[0]
        if len(ranked) > 1:
            meta_obj["title_b"] = ranked[1]
            print(f"  [CTR Scorer {lang.upper()}] Picked A: {winner} | B: {ranked[1]} (from {len(ranked)} candidates)", flush=True)
        return winner

    plan["meta_hi"]["title"] = _pick_best_title(plan["meta_hi"], "hi")
    plan["meta_en"]["title"] = _pick_best_title(plan["meta_en"], "en")
    print("Hindi Title:  ", plan["meta_hi"]["title"])
    print("English Title:", plan["meta_en"]["title"])

    all_scenes = []
    seq = 1
    prev_recap = "Opening of the story (start with a 15-second flash-forward cold open hook)."

    for ch in plan["chapters"]:
        print(f"Writing Chapter {ch['number']}: {ch['title_en']}...", flush=True)
        ch_prompt = f'''
Write Chapter {ch['number']} ({ch['title_en']}) of "{plan['meta_en']['title']}".
HINDI LOCALIZATION: company={plan.get('company_name_hi', plan.get('company_name', 'Apex Group'))}, names={json.dumps(plan.get('character_names_hi', {}))}, setting={plan.get('setting_hi', 'Mumbai')}
ENGLISH LOCALIZATION: company={plan.get('company_name_en', plan.get('company_name', 'Sterling Holdings'))}, names={json.dumps(plan.get('character_names_en', {}))}, setting={plan.get('setting_en', 'New York')}
CHARACTER TAGS: {json.dumps(plan['character_tags'])}
PREVIOUS CHAPTER RECAP (continue smoothly from here): {prev_recap}
CURRENT CHAPTER BEATS: {ch['beats']}

CRITICAL RULES:
1. For EVERY scene, write BOTH 'lines_hi' and 'lines_en' conveying the EXACT same story beat (1 to 2 short lines, ~28-35 words per scene).
2. In 'lines_hi', write ALL Hindi & English words in DEVANAGARI script for natural Hindi TTS. Use the HINDI LOCALIZATION names, Indian setting, and ₹ / crore / lakh currency.
3. In 'lines_en', write crisp, dramatic, natural English storytelling/dialogue. STRICTLY use ONLY the ENGLISH LOCALIZATION names, Western/global setting, and $ / million / billion USD (e.g., convert ₹12,000 -> $1,500/month, ₹500 crore -> $60 million). ZERO Indian names, rupees, lakhs, crores, or Hinglish words in 'lines_en'!
4. VOICE PACING & EMOTION: Write like a real dramatic storyteller — use short punchy sentences, natural commas, and '...' ellipses right before emotional twists or reveals so TTS breathes and pauses naturally.
5. 'speaker' must be one of: "narrator", "male_lead", "female", "villain", "father".
6. 'booru_tags' MUST be comma-separated anime/manhwa visual tags focusing on ONE solo character (copy their exact tag string from CHARACTER TAGS) + varied camera framing + expression + setting. NEVER put 2+ people in booru_tags!

SHOT-VARIETY DIRECTOR RULES (never repeat the same shot type twice in a row):
- wide establishing shot (environment, rain, mansion, city skyline)
- over-the-shoulder shot (dialogue tension)
- extreme close-up on eyes or clenched hand (emotional/impact spike)
- dramatic low-angle hero shot (MC aura/reveal)
- shocked reaction close-up (bystanders, villain, family)
- crisp side-profile silhouette (mystery/mood)

Return ONLY a JSON array of EXACTLY {SCENES_PER_CHAPTER} scenes with keys:
- id
- lines_hi: [{{"speaker": "narrator|male_lead|female|villain|father", "text": "Devanagari Hinglish text for TTS", "text_hinglish": "Same line in clean Roman Hinglish for Shorts captions"}}]
- lines_en: [{{"speaker": "narrator|male_lead|female|villain|father", "text": "English text"}}]
- booru_tags: "comma-separated anime/manhwa visual tags"
- mood: "dramatic|emotional|luxury|tension"
- motion: "zoom_in|zoom_out|pan_left|pan_right|drift_up"
'''
        scenes = gen_json(ch_prompt)
        for s in scenes:
            s["id"] = f"scene_{seq:03d}"
            s["chapter_num"] = ch["number"]
            s["chapter_hi"] = ch["title_hi"]
            s["chapter_en"] = ch["title_en"]
            raw_tags = (
                s.get("booru_tags")
                or s.get("image_prompt")
                or s.get("visual_tags")
                or s.get("prompt")
                or "1boy, solo, dramatic expression, modern luxury interior, cinematic lighting"
            )
            s["booru_tags"] = raw_tags
            s["image_prompt"] = f"{raw_tags}, {STYLE_TAGS}"
            s["full_prompt"] = s["image_prompt"]
            all_scenes.append(s)
            seq += 1

        tail_lines = [l["text"] for sc in scenes[-2:] for l in sc.get("lines_en", [])]
        prev_recap = " ".join(tail_lines)[-400:]

    script_data = {
        "channel_name": CHANNEL_NAME,
        "meta_hi": plan["meta_hi"],
        "meta_en": plan["meta_en"],
        "thumbnail_prompt": f"{plan['thumbnail_booru_tags']}, {STYLE_TAGS}",
        "scenes": all_scenes,
    }
    script_path.write_text(json.dumps(script_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Bilingual script complete: {len(all_scenes)} scenes generated!")
    return script_data


# ==============================================================================
# 3. COPYRIGHT-FREE MOOD BGM (JAMENDO / LOCAL AMBIENT PADS) + WHOOSH SFX
# ==============================================================================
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


def _make_silence_mp3(out_mp3: Path, duration: int = 25):
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", str(duration), "-b:a", "128k", str(out_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _make_ambient_pad_mp3(mood: str, out_mp3: Path, duration: int = 30):
    """Synthesize a warm, subtle, 100% copyright-free cinematic ambient pad (no API key needed)."""
    sr = 44100
    t = np.linspace(0, duration, sr * duration, endpoint=False, dtype=np.float32)
    chords = {
        "dramatic":  [110.0, 130.81, 164.81, 220.0],   # Am deep cinematic
        "emotional": [130.81, 155.56, 196.0, 233.08],  # Cm warm melancholic
        "luxury":    [146.83, 174.61, 220.0, 261.63],  # Dm7 smooth lounge
        "tension":   [92.50, 110.0, 138.59, 146.83],   # F# dark suspense drone
    }
    freqs = chords.get(mood, chords["dramatic"])
    left = np.zeros_like(t)
    right = np.zeros_like(t)
    for i, f in enumerate(freqs):
        lfo = 0.65 + 0.35 * np.sin(2 * np.pi * (0.08 + 0.03 * i) * t + i)
        detune = 0.25 if i % 2 == 0 else -0.25
        tone_l = np.sin(2 * np.pi * f * t) * 0.55 + np.sin(2 * np.pi * (f * 2.0) * t) * 0.12
        tone_r = np.sin(2 * np.pi * (f + detune) * t) * 0.55 + np.sin(2 * np.pi * ((f + detune) * 2.0) * t) * 0.12
        left += tone_l * lfo
        right += tone_r * lfo
    # Gentle pulse for tension/dramatic moods
    if mood in ("tension", "dramatic"):
        pulse = 0.78 + 0.22 * np.sin(2 * np.pi * (0.5 if mood == "tension" else 0.25) * t)
        left *= pulse
        right *= pulse
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-8
    stereo_int16 = np.int16((stereo / peak) * 18000)
    raw_wav = out_mp3.with_suffix(".wav")
    import scipy.io.wavfile as wavfile
    wavfile.write(str(raw_wav), sr, stereo_int16)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_wav),
            "-af", "lowpass=f=900,aecho=0.8:0.85:60:0.35,afade=t=in:st=0:d=2.0,afade=t=out:st=27.5:d=2.5,loudnorm=I=-22:TP=-2:LRA=8",
            "-ar", "44100", "-ac", "2", "-b:a", "128k", str(out_mp3),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_wav.unlink(missing_ok=True)


def prepare_audio_assets() -> dict:
    assets = {}
    for mood, query in MOOD_QUERIES.items():
        mp3_out = BGM_DIR / f"{mood}.mp3"
        if mp3_out.exists() and mp3_out.stat().st_size > 10_000:
            assets[mood] = mp3_out
            continue

        raw_mp3 = BGM_DIR / f"{mood}_raw.mp3"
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

    whoosh_mp3 = BGM_DIR / "whoosh.mp3"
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

    # #7 Procedural emotion-matched SFX pack (100% copyright-free, generated locally)
    import scipy.io.wavfile as wavfile

    def _save_sfx(name, samples, af_chain, sr=44100):
        out_p = BGM_DIR / f"{name}.mp3"
        if not out_p.exists():
            peak = float(np.max(np.abs(samples))) + 1e-8
            wav_tmp = BGM_DIR / f"_{name}_tmp.wav"
            wavfile.write(str(wav_tmp), sr, np.int16((samples / peak) * 26000))
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wav_tmp), "-af", af_chain, "-ar", "44100", "-ac", "2", "-b:a", "128k", str(out_p)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            wav_tmp.unlink(missing_ok=True)
        assets[name] = out_p

    sr = 44100
    # Deep bass impact thump (slap, door slam, shock)
    t_imp = np.linspace(0, 0.75, int(sr * 0.75), endpoint=False, dtype=np.float32)
    freq_env = 120.0 * np.exp(-6.0 * t_imp) + 38.0
    imp = np.sin(2 * np.pi * np.cumsum(freq_env) / sr) * np.exp(-5.0 * t_imp)
    _save_sfx("impact", imp, "lowpass=f=450,afade=t=out:st=0.5:d=0.25")

    # Subtle phone ring / notification chime
    t_rng = np.linspace(0, 0.9, int(sr * 0.9), endpoint=False, dtype=np.float32)
    env_r = np.where((t_rng % 0.45) < 0.28, np.exp(-4.0 * (t_rng % 0.45)), 0.0)
    rng_sig = (np.sin(2 * np.pi * 880 * t_rng) + 0.5 * np.sin(2 * np.pi * 1175 * t_rng)) * env_r
    _save_sfx("ring", rng_sig, "afade=t=out:st=0.75:d=0.15")

    # Tense low double-thump heartbeat
    t_hb = np.linspace(0, 1.4, int(sr * 1.4), endpoint=False, dtype=np.float32)
    hb1 = np.sin(2 * np.pi * 58 * t_hb) * np.exp(-18.0 * np.maximum(0.0, t_hb - 0.05)) * (t_hb >= 0.05)
    hb2 = 0.75 * np.sin(2 * np.pi * 52 * t_hb) * np.exp(-20.0 * np.maximum(0.0, t_hb - 0.34)) * (t_hb >= 0.34)
    _save_sfx("heartbeat", hb1 + hb2, "lowpass=f=220,afade=t=out:st=1.1:d=0.3")

    # Procedural room/weather ambience loops (100% copyright-free, generated locally)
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
        amb_p = BGM_DIR / f"{amb_name}.mp3"
        if not amb_p.exists():
            subprocess.run(cmd_base + [str(amb_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assets[amb_name] = amb_p

    print("Audio assets ready:", list(assets.keys()))
    return assets


# ==============================================================================
# 4. IMAGE GENERATION (CLOUDFLARE WORKERS AI + OPTIONAL HF ZEROGPU FALLBACK)
# ==============================================================================
_HF_IMG_CLIENT = None
_CF_ACCTS = []
_CF_DEAD_ACCTS = set()


def _get_cf_accounts():
    global _CF_ACCTS
    if not _CF_ACCTS:
        for suf in ("", "_2"):
            a = get_secret(f"CF_ACCOUNT_ID{suf}")
            t = get_secret(f"CF_API_TOKEN{suf}")
            if a and t:
                _CF_ACCTS.append((f"CF{suf or '_1'}", a, t))
    return [acc for acc in _CF_ACCTS if acc[0] not in _CF_DEAD_ACCTS]


def _role_seed(prompt: str, idx: int = 0) -> int:
    """#6 Deterministic seed lock per main character role for better visual consistency."""
    p = prompt.lower()
    if "1girl" in p or "woman" in p or "female" in p:
        return 20262222
    if "villain" in p or "smug" in p or "arrogant" in p or "wine red" in p:
        return 20263333
    if "middle-aged" in p or "father" in p or "greying" in p or "elderly" in p:
        return 20264444
    if "1boy" in p or "male_lead" in p or "protagonist" in p:
        return 20261111
    return 20260000 + idx


def _sanitize_cf_nsfw_prompt(prompt: str) -> str:
    replacements = [
        (r"\b(bleeding|bloody|blood)\b", "dramatic red glow"),
        (r"\b(slapping|slapped|slap|punching|punched|hitting)\b", "tense confrontation"),
        (r"\b(bruise|bruised|wound|wounded|scar|injured|injury)\b", "dramatic shadow"),
        (r"\b(killing|killed|kill|murder|corpse|dead body)\b", "defeated silhouette"),
        (r"\b(bedroom|bed)\b", "modern luxury room"),
        (r"\b(undress|lingerie|bikini|cleavage|revealing|tight dress|bare chest)\b", "elegant formal attire"),
        (r"\b(gun|knife|weapon|stabbing)\b", "dramatic tension"),
    ]
    out = prompt
    for pat, repl in replacements:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out + ", wholesome PG-13 dramatic anime illustration, fully clothed"


def _gen_image_cloudflare(prompt: str, out_png: Path, retries: int = 4, seed: int = None):
    if not _get_cf_accounts():
        raise RuntimeError("CF_ACCOUNT_ID/CF_API_TOKEN secrets are required (or all CF accounts exhausted)!")

    clean_prompt = " ".join(prompt.split())[:1500]
    # Cloudflare flux-1-schnell rejects unknown '/seed' property (HTTP 400 code 5006)
    payload_candidates = [
        {"prompt": clean_prompt, "steps": IMG_STEPS},
        {"prompt": clean_prompt},
    ]

    last_err = None
    for attempt in range(1, retries + 1):
        live_accts = _get_cf_accounts()
        if not live_accts:
            break
        for label, acct, token in list(live_accts):
            url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{CF_MODEL}"
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
            try:
                r = None
                for pi, payload in enumerate(payload_candidates):
                    r = requests.post(url, headers=headers, json=payload, timeout=90)
                    if r.status_code == 400:
                        print(f"    [{label} 400 payload#{pi+1}]: {r.text[:350]}", flush=True)
                        if "8007" in r.text or "nsfw" in r.text.lower():
                            clean_prompt = _sanitize_cf_nsfw_prompt(clean_prompt)
                            for p_cand in payload_candidates:
                                p_cand["prompt"] = clean_prompt
                            print(f"    [{label}] Sanitized prompt after 8007 NSFW false-positive — retrying cleanly.", flush=True)
                            r = requests.post(url, headers=headers, json={"prompt": clean_prompt, "steps": IMG_STEPS}, timeout=90)
                            if r.status_code != 400:
                                break
                        continue
                    break

                if r.status_code == 429:
                    body = r.text[:350]
                    if "4006" in body or "10,000 neurons" in body:
                        print(f"    [{label}] Daily free quota exhausted — switching to next CF account!", flush=True)
                        _CF_DEAD_ACCTS.add(label)
                        last_err = RuntimeError(f"HTTP 429 ({label}): {body}")
                        continue
                    wait = 4 * attempt
                    print(f"    [{label} 429 rate-limit] waiting {wait}s...", flush=True)
                    time.sleep(wait)
                    last_err = RuntimeError(f"HTTP 429 ({label}): {body}")
                    continue
                if r.status_code >= 500:
                    time.sleep(3 * attempt)
                    last_err = RuntimeError(f"HTTP {r.status_code} ({label}): {r.text[:250]}")
                    continue

                if not r.ok:
                    raise RuntimeError(f"HTTP {r.status_code} ({label}): {r.text[:350]}")

                if "application/json" in r.headers.get("Content-Type", ""):
                    data = r.json()
                    b64 = data.get("result", {}).get("image")
                    if not b64:
                        raise RuntimeError(f"Unexpected CF JSON ({label}): {str(data)[:250]}")
                    img_bytes = base64.b64decode(b64)
                else:
                    img_bytes = r.content

                Image.open(io.BytesIO(img_bytes)).convert("RGB").save(out_png, format="PNG")
                return
            except Exception as e:
                last_err = e
        if attempt < retries and _get_cf_accounts():
            time.sleep(2 * attempt)
    raise RuntimeError(f"Cloudflare image failed after {retries} retries: {last_err}")


def _gen_image_hf_space(prompt: str, out_png: Path, space_id: str = "cagliostrolab/animagine-xl-3.1", seed: int = 0):
    global _HF_IMG_CLIENT
    from gradio_client import Client

    hf_token = get_secret("HF_TOKEN")
    if _HF_IMG_CLIENT is None:
        _HF_IMG_CLIENT = Client(space_id, token=hf_token or None, httpx_kwargs={"timeout": 180})
    # Exact 15 positional inputs for cagliostrolab/animagine-xl-3.1 api_name="/run"
    res = _HF_IMG_CLIENT.predict(
        prompt[:1500],
        "lowres, bad anatomy, bad hands, text, watermark, signature, blurry, speech bubble, extra limbs, distorted face",
        int(seed or 0),
        int(IMG_WIDTH),
        int(IMG_HEIGHT),
        6.5,
        20,
        "Euler a",
        "Custom",
        "(None)",
        "Standard v3.1",
        False,
        0.55,
        1.5,
        True,
        api_name="/run",
    )
    item = res[0] if isinstance(res, (list, tuple)) else res
    if isinstance(item, list) and item:
        item = item[0]
    if isinstance(item, (list, tuple)) and item:
        item = item[0]
    src = item["image"] if isinstance(item, dict) else item
    if isinstance(src, dict):
        src = src.get("path") or src.get("url")
    shutil.copy(str(src), str(out_png))


def generate_image(prompt: str, out_png: Path, seed: int = None):
    if IMAGE_PROVIDER == "hf_space":
        return _gen_image_hf_space(prompt, out_png, seed=seed or 0)
    try:
        return _gen_image_cloudflare(prompt, out_png, seed=seed)
    except Exception as cf_err:
        if get_secret("HF_TOKEN"):
            print(f"    [CF error -> HF ZeroGPU fallback]: {cf_err}", flush=True)
            return _gen_image_hf_space(prompt, out_png, seed=seed or 0)
        raise


def generate_all_images(script_data: dict):
    all_scenes = script_data["scenes"]
    t0 = time.time()
    generated = 0
    for idx, s in enumerate(all_scenes, 1):
        out_img = IMG_DIR / f"{s['id']}.png"
        if out_img.exists() and out_img.stat().st_size > 10_000:
            continue
        prompt = s.get("full_prompt") or s.get("image_prompt") or s.get("booru_tags", "")
        generate_image(prompt, out_img, seed=_role_seed(prompt, idx))
        generated += 1
        if generated % 5 == 0 or idx == len(all_scenes):
            elapsed = time.time() - t0
            eta_min = ((elapsed / max(1, generated)) * (len(all_scenes) - idx)) / 60
            print(f"[{IMAGE_PROVIDER.upper()}] {idx}/{len(all_scenes)} ready | new={generated} | ETA {eta_min:.1f}m", flush=True)

    thumb_img = IMG_DIR / "thumbnail_bg.png"
    if not thumb_img.exists() or thumb_img.stat().st_size < 10_000:
        print("Generating hero thumbnail_bg.png...", flush=True)
        try:
            generate_image(script_data["thumbnail_prompt"], thumb_img, seed=20269999)
        except Exception as tb_err:
            print(f"[THUMB] thumbnail_bg generation skipped ({tb_err}) — reusing best scene image.", flush=True)
            mid_cand = IMG_DIR / f"{all_scenes[len(all_scenes)//2]['id']}.png"
            fallback_src = mid_cand if mid_cand.exists() else next(iter(sorted(IMG_DIR.glob("*.png"))), None)
            if fallback_src and fallback_src.exists():
                shutil.copy2(fallback_src, thumb_img)

    # Optional remote LTX-Video cold-open hook (first 2 scenes via live HF ZeroGPU Spaces)
    hf_token = get_secret("HF_TOKEN")
    if ENABLE_AI_HOOK and hf_token:
        from gradio_client import Client, handle_file

        ltx_spaces = ("Lightricks/ltx-video-distilled", "DeepRat/LTX-Video-ZeroGPU-Optimized")
        ltx_client = None
        ltx_space_name = ""
        for sp in ltx_spaces:
            try:
                print(f"Connecting to {sp} ZeroGPU Space for animated cold-open hook...", flush=True)
                ltx_client = Client(sp, token=hf_token, httpx_kwargs={"timeout": 240})
                ltx_space_name = sp
                break
            except Exception as ce:
                print(f"  [LTX connect skipped] {sp}: {ce}", flush=True)

        if ltx_client is not None:
            for hs in all_scenes[:2]:
                sid = hs["id"]
                src_png = IMG_DIR / f"{sid}.png"
                out_hook = HOOK_DIR / f"{sid}.mp4"
                if src_png.exists() and not out_hook.exists():
                    try:
                        kw = dict(
                            prompt=hs.get("image_prompt", "") + ", subtle cinematic animation, blinking, hair swaying, rain falling, slow smooth camera motion",
                            negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted, morphing face",
                            input_image_filepath=handle_file(str(src_png)),
                            input_video_filepath=None,
                            height_ui=512,
                            width_ui=768,
                            mode="image-to-video",
                            duration_ui=3.0,
                            ui_frames_to_use=9,
                            seed_ui=42,
                            randomize_seed=True,
                            ui_guidance_scale=1.0,
                            improve_texture_flag=True,
                            api_name="/image_to_video",
                        )
                        if "DeepRat" in ltx_space_name:
                            kw["slow_motion_flag"] = False
                        res = ltx_client.predict(**kw)
                        vid_path = res[0] if isinstance(res, (list, tuple)) else res
                        if isinstance(vid_path, dict):
                            vid_path = vid_path.get("video", vid_path.get("path"))
                        shutil.copy(str(vid_path), str(out_hook))
                        print(f"  [LTX-Video ZeroGPU] Animated hook ready: {out_hook.name}", flush=True)
                    except Exception as e:
                        print(f"  [LTX-Video {sid} skipped -> Ken Burns fallback]: {e}", flush=True)
        else:
            print("[LTX-Video unavailable -> smooth Ken Burns fallback]")
    else:
        print("[LTX-Video hook skipped — set HF_TOKEN & ENABLE_AI_HOOK=true to enable]")


# ==============================================================================
# 5. MULTI-VOICE TTS (KOKORO-82M FOR ENGLISH & HINDI + EDGE-TTS FALLBACK)
# ==============================================================================
KOKORO_PIPE = None
KOKORO_PIPE_HI = None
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


def _synth_kokoro(text: str, speaker: str, out_mp3: Path, lang: str = "en"):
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
    wav_tmp = out_mp3.with_suffix(".wav")
    sf.write(str(wav_tmp), np.concatenate(chunks), 24000)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_tmp), "-ar", "24000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "96k", str(out_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wav_tmp.unlink(missing_ok=True)


def audio_dur(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(r.stdout)["format"]["duration"])


_DEAD_EDGE_VOICES = set()


async def _synth_line(text: str, speaker: str, lang: str, out_mp3: Path, sem: asyncio.Semaphore, retries: int = 6):
    clean = " ".join(text.strip().split())
    if (lang == "en" and KOKORO_PIPE is not None) or (lang == "hi" and KOKORO_PIPE_HI is not None):
        try:
            async with sem:
                await asyncio.to_thread(_synth_kokoro, clean, speaker, out_mp3, lang)
            if out_mp3.exists() and out_mp3.stat().st_size > 500:
                return
        except Exception as e:
            print(f"  [Kokoro fallback -> edge-tts] {lang}/{speaker}: {e}", flush=True)
    voice, rate, pitch = VOICE_MAPS[lang].get(speaker, VOICE_MAPS[lang]["narrator"])
    fallback_voice = "hi-IN-MadhurNeural" if lang == "hi" else "en-US-AndrewNeural"
    if voice in _DEAD_EDGE_VOICES:
        voice = fallback_voice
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
                await edge_tts.Communicate(text=clean, voice=use_voice, rate=use_rate, pitch=use_pitch).save(str(out_mp3))
                if out_mp3.exists() and out_mp3.stat().st_size > 500:
                    return
            except Exception as e:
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


async def _synth_scene(s: dict, lang: str, sem: asyncio.Semaphore, gap_mp3: Path, tail_mp3: Path):
    lang_dir = AUDIO_DIR / lang
    final_mp3 = lang_dir / f"{s['id']}.mp3"
    if final_mp3.exists() and final_mp3.stat().st_size > 1000:
        return s["id"], audio_dur(final_mp3)

    lines = s.get(f"lines_{lang}") or [{"speaker": "narrator", "text": s[f"narration_{lang}"]}]
    parts = []
    for li, ln in enumerate(lines):
        txt = ln.get("text", "").strip()
        if not txt:
            continue
        part_mp3 = lang_dir / f"_tmp_{s['id']}_{li:02d}.mp3"
        await _synth_line(txt, ln.get("speaker", "narrator"), lang, part_mp3, sem)
        parts.append(part_mp3)

    if not parts:
        raise RuntimeError(f"No speech text for {s['id']} ({lang})")

    lst = lang_dir / f"_lst_{s['id']}.txt"
    entries = []
    for idx_p, p in enumerate(parts):
        entries.append(f"file '{p.as_posix()}'")
        if idx_p < len(parts) - 1:
            entries.append(f"file '{gap_mp3.as_posix()}'")
    entries.append(f"file '{tail_mp3.as_posix()}'")
    lst.write_text("\n".join(entries), encoding="utf-8")

    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:a", "libmp3lame", "-b:a", "96k", "-ar", "24000", "-ac", "1", str(final_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for p in parts:
        p.unlink(missing_ok=True)
    lst.unlink(missing_ok=True)
    return s["id"], audio_dur(final_mp3)


async def generate_all_tts(script_data: dict):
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

    gap_mp3 = AUDIO_DIR / "_gap_320ms.mp3"
    tail_mp3 = AUDIO_DIR / "_tail_450ms.mp3"
    for p, d in ((gap_mp3, 0.32), (tail_mp3, 0.45)):
        if not p.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", str(d), "-c:a", "libmp3lame", "-b:a", "64k", str(p)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    for lang in LANGUAGES:
        sem = asyncio.Semaphore(2)
        results = await asyncio.gather(*[_synth_scene(s, lang, sem, gap_mp3, tail_mp3) for s in script_data["scenes"]])
        durations = dict(results)
        (WORK_DIR / f"durations_{lang}.json").write_text(json.dumps(durations, indent=2), encoding="utf-8")
        print(f"[{lang.upper()}] TTS complete: {sum(durations.values())/60:.2f} min across {len(durations)} scenes", flush=True)


# ==============================================================================
# 6. VIDEO RENDERING, THUMBNAILS, SHORTS & SEO METADATA (CPU LIBX264)
# ==============================================================================
_KX_EXTRA_TAGS = [
    "emotional story", "moral story", "karma story", "revenge story",
    "family drama", "billionaire story", "secret billionaire", "hidden identity",
    "plot twist", "heart touching story", "hindi kahani", "english story",
    "hindi story", "inspiring story", "ceo story", "boss revenge",
    "undercover boss", "life lesson", "storytelling", "best story",
    "viral story", "trending story", "drama story", "short story",
    "bedtime story", "audio story", "story", "karma", "twist", "drama",
    "revenge", "billionaire", "ceo", "family", "hindi", "english", "moral",
    "kahani", "kahaanix", "shorts", "viral", "rich", "poor", "boss",
]


def _yt_quoted_len(tags_list: list[str]) -> int:
    if not tags_list:
        return 0
    return sum(len(t) + (2 if " " in t else 0) for t in tags_list) + (len(tags_list) - 1)


def _pack_tags(tags, extras, limit=490, min_chars=459):
    seen, out = set(), []
    for raw in list(tags) + list(extras) + _KX_EXTRA_TAGS:
        t = re.sub(r"[<>]", "", str(raw)).strip().lower()
        if not t or t in seen or len(t) > 30:
            continue
        if _yt_quoted_len(out + [t]) > limit:
            continue
        seen.add(t)
        out.append(t)
        if _yt_quoted_len(out) >= 480:
            break
    if _yt_quoted_len(out) < min_chars:
        for raw in sorted(list(extras) + _KX_EXTRA_TAGS, key=len):
            t = re.sub(r"[<>]", "", str(raw)).strip().lower()
            if not t or t in seen or len(t) > 30:
                continue
            if _yt_quoted_len(out + [t]) <= limit:
                seen.add(t)
                out.append(t)
            if _yt_quoted_len(out) >= min_chars:
                break
    return ",".join(out)

def _font(sz: int):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def _fit_font(draw, text: str, max_width: int, start_size: int, min_size: int = 36):
    sz = start_size
    while sz >= min_size:
        f = _font(sz)
        bb = draw.textbbox((0, 0), text, font=f)
        if (bb[2] - bb[0]) <= max_width:
            return f
        sz -= 4
    return _font(min_size)


def _draw_gradient(img, y_start, y_end, max_alpha=220, top_down=False):
    w, h = img.size
    grad = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad)
    span = max(1, y_end - y_start)
    for y in range(y_start, y_end):
        t = (y - y_start) / span
        if top_down:
            t = 1.0 - t
        alpha = int(max_alpha * (t ** 1.35))
        gdraw.line([(0, y), (w, y)], fill=(0, 0, 0, alpha))
    return Image.alpha_composite(img.convert("RGBA"), grad)


def _draw_styled_hook(canvas_rgba, text, center_x, y, max_width, start_size, fill_color, glow_color, stroke_w=10):
    w, h = canvas_rgba.size
    tmp_draw = ImageDraw.Draw(canvas_rgba)
    font = _fit_font(tmp_draw, text, max_width, start_size)
    bb = tmp_draw.textbbox((0, 0), text, font=font)
    tx = center_x - (bb[2] - bb[0]) // 2

    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow_layer).text((tx, y), text, font=font, fill=(*glow_color, 210), stroke_width=stroke_w + 8, stroke_fill=(*glow_color, 210))
    canvas_rgba = Image.alpha_composite(canvas_rgba, glow_layer.filter(ImageFilter.GaussianBlur(radius=10)))

    txt_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_layer)
    td.text((tx + 5, y + 6), text, font=font, fill=(0, 0, 0, 230), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 230))
    td.text((tx, y), text, font=font, fill=(*fill_color, 255), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 255))
    return Image.alpha_composite(canvas_rgba, txt_layer)


def _cover_vignette(canvas: Image.Image) -> Image.Image:
    W, H = canvas.size
    vig = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(vig)
    for i in range(40):
        alpha = int(125 * ((1 - i / 40) ** 2.2))
        d.rectangle([(i * 3, i * 2), (W - i * 3, H - i * 2)], outline=(5, 5, 10, alpha), width=4)
    return Image.alpha_composite(canvas.convert("RGBA"), vig)


def _cover_text(draw, x, y, text, font, fill_rgb, stroke_w=8):
    draw.text((x + 5, y + 6), text, font=font, fill=(0, 0, 0, 235), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 235))
    draw.text((x, y), text, font=font, fill=(*fill_rgb, 255), stroke_width=stroke_w, stroke_fill=(12, 12, 16, 255))


def _fit_cover_font(draw, text: str, max_w: int, start_size: int = 86, stroke_w: int = 8):
    sz = start_size
    while sz >= 40:
        f = _font(sz)
        if draw.textbbox((0, 0), text, font=f, stroke_width=stroke_w)[2] <= max_w:
            return f, sz
        sz -= 4
    return _font(40), 40


import base64 as _b64
import html as _html

_HUD_THEMES = {
    "cyan": {
        "frame": "#00E5FF",
        "glow": "rgba(0, 229, 255, 0.72)",
        "bg1": "rgba(18, 128, 168, 0.86)",
        "bg2": "rgba(8, 62, 92, 0.90)",
        "top": "#FFD428",
        "bot": "#FFFFFF",
        "badge_bg": "rgba(0, 170, 210, 0.92)",
    },
    "crimson": {
        "frame": "#FF3B47",
        "glow": "rgba(255, 59, 71, 0.72)",
        "bg1": "rgba(138, 22, 34, 0.86)",
        "bg2": "rgba(62, 9, 16, 0.90)",
        "top": "#FFD428",
        "bot": "#FFFFFF",
        "badge_bg": "rgba(210, 28, 40, 0.92)",
    },
    "gold": {
        "frame": "#FFC83D",
        "glow": "rgba(255, 200, 61, 0.70)",
        "bg1": "rgba(132, 94, 16, 0.86)",
        "bg2": "rgba(66, 44, 6, 0.90)",
        "top": "#FFF3A8",
        "bot": "#FFFFFF",
        "badge_bg": "rgba(210, 152, 20, 0.92)",
    },
}


def pick_hud_theme(text: str) -> str:
    low = (text or "").lower()
    if any(k in low for k in ("system", "oracle", "vault", "tech", "ai ", "level", "awakened", "hack", "quantum", "stock")):
        return "cyan"
    if any(k in low for k in ("revenge", "betray", "fired", "slap", "karma", "destroy", "expose", "humiliat", "trap", "dead", "murder", "nikal", "badla")):
        return "crimson"
    if any(k in low for k in ("billionaire", "millionaire", "crore", "lakh", "tycoon", "empire", "owner", "ceo", "auction", "diamond", "rich", "gold", "maalik")):
        return "gold"
    return "cyan"


def build_hud_html(img_path: Path, top_text: str, bot_text: str, theme_name: str = "cyan", badge_text: str = "") -> str:
    th = _HUD_THEMES.get(theme_name, _HUD_THEMES["cyan"])
    raw = img_path.read_bytes()
    mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else ("image/webp" if img_path.suffix.lower() == ".webp" else "image/png")
    img_uri = f"data:{mime};base64,{_b64.b64encode(raw).decode('ascii')}"
    t_esc = _html.escape(top_text.strip())
    b_esc = _html.escape(bot_text.strip())
    badge_html = ""
    if badge_text.strip():
        badge_html = f'<div class="ep-badge">{_html.escape(badge_text.strip())}</div>'
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Anton&family=Montserrat:wght@900&display=swap">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 1280px; height: 720px; overflow: hidden; background: #070b12; }}
  .stage {{ position: relative; width: 1280px; height: 720px; overflow: hidden; }}
  .hero {{
    position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: cover; object-position: 35% 22%;
    filter: contrast(1.16) saturate(1.22) brightness(1.02);
  }}
  .vignette {{
    position: absolute; inset: 0;
    background:
      radial-gradient(ellipse at 28% 40%, rgba(0,0,0,0) 46%, rgba(4,8,16,0.58) 100%),
      linear-gradient(135deg, rgba(0,0,0,0) 50%, rgba(4,10,20,0.42) 100%);
  }}
  .ep-badge {{
    position: absolute; top: 26px; left: 26px;
    padding: 8px 20px;
    font-family: "Montserrat", "DejaVu Sans", sans-serif;
    font-weight: 900; font-size: 24px; letter-spacing: 1.5px; color: #fff;
    background: {th["badge_bg"]};
    border: 2px solid {th["frame"]};
    clip-path: polygon(10px 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
    box-shadow: 0 0 16px {th["glow"]};
    text-shadow: 0 2px 6px rgba(0,0,0,0.85);
  }}
  .hud-wrap {{
    position: absolute; right: 34px; bottom: 32px;
    width: 560px; height: 268px;
    filter: drop-shadow(0 0 16px {th["glow"]}) drop-shadow(0 6px 20px rgba(0,0,0,0.75));
  }}
  .hud-svg {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
  .hud-text {{
    position: absolute; inset: 22px 28px;
    display: flex; flex-direction: column;
    justify-content: center; align-items: center;
    text-align: center; gap: 4px;
  }}
  .line {{
    font-family: "Montserrat", "Anton", "DejaVu Sans", "Liberation Sans", sans-serif;
    font-weight: 900; text-transform: uppercase;
    white-space: nowrap; line-height: 1.02;
    paint-order: stroke fill;
  }}
  .top {{
    font-size: 62px; color: {th["top"]};
    -webkit-text-stroke: 8px #071018;
    text-shadow: 0 4px 10px rgba(0,0,0,0.85);
  }}
  .bot {{
    font-size: 76px; color: {th["bot"]};
    -webkit-text-stroke: 9px #071018;
    text-shadow: 0 5px 12px rgba(0,0,0,0.92);
  }}
</style>
</head>
<body>
<div class="stage">
  <img class="hero" src="{img_uri}" alt="bg">
  <div class="vignette"></div>
  {badge_html}
  <div class="hud-wrap">
    <svg class="hud-svg" viewBox="0 0 560 268" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="glass" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{th["bg1"]}"/>
          <stop offset="100%" stop-color="{th["bg2"]}"/>
        </linearGradient>
        <pattern id="scan" width="4" height="6" patternUnits="userSpaceOnUse">
          <rect width="4" height="2" fill="rgba(255,255,255,0.04)"/>
        </pattern>
      </defs>
      <polygon points="34,12 526,12 548,34 548,234 526,256 34,256 12,234 12,34" fill="url(#glass)" stroke="{th["frame"]}" stroke-width="5"/>
      <polygon points="34,12 526,12 548,34 548,234 526,256 34,256 12,234 12,34" fill="url(#scan)"/>
      <polygon points="44,24 516,24 536,44 536,224 516,244 44,244 24,224 24,44" fill="none" stroke="rgba(255,255,255,0.45)" stroke-width="2"/>
      <line x1="80" y1="12" x2="180" y2="12" stroke="#FFFFFF" stroke-width="7" stroke-linecap="round"/>
      <line x1="380" y1="256" x2="480" y2="256" stroke="#FFFFFF" stroke-width="7" stroke-linecap="round"/>
      <line x1="12" y1="78" x2="12" y2="190" stroke="{th["frame"]}" stroke-width="9"/>
      <line x1="548" y1="78" x2="548" y2="190" stroke="{th["frame"]}" stroke-width="9"/>
      <polyline points="62,24 18,68" fill="none" stroke="{th["frame"]}" stroke-width="3"/>
      <polyline points="498,24 542,68" fill="none" stroke="{th["frame"]}" stroke-width="3"/>
      <polyline points="62,244 18,200" fill="none" stroke="{th["frame"]}" stroke-width="3"/>
      <polyline points="498,244 542,200" fill="none" stroke="{th["frame"]}" stroke-width="3"/>
    </svg>
    <div class="hud-text">
      <div class="line top" id="l1">{t_esc}</div>
      {f'<div class="line bot" id="l2">{b_esc}</div>' if b_esc else ''}
    </div>
  </div>
</div>
<script>
  function fitLine(el, maxW, minPx) {{
    if (!el) return;
    let sz = parseFloat(getComputedStyle(el).fontSize);
    while (el.scrollWidth > maxW && sz > minPx) {{
      sz -= 2;
      el.style.fontSize = sz + "px";
    }}
  }}
  function fitAll() {{
    fitLine(document.getElementById("l1"), 488, 28);
    fitLine(document.getElementById("l2"), 488, 32);
  }}
  document.fonts.ready.then(fitAll);
  fitAll();
</script>
</body>
</html>"""


def render_hud_thumbnail_playwright(img_path: Path, top_text: str, bot_text: str, out_jpg: Path, theme_name: str = "cyan", badge_text: str = "") -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        print(f"[THUMB] Playwright unavailable ({e}) — using full-bleed Pillow HUD fallback.", flush=True)
        return False
    try:
        doc = build_hud_html(img_path, top_text, bot_text, theme_name=theme_name, badge_text=badge_text)
        tmp_png = out_jpg.with_suffix(".hud_tmp.png")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
            page.set_content(doc, wait_until="domcontentloaded", timeout=15000)
            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
            page.evaluate("() => document.fonts.ready")
            page.wait_for_timeout(180)
            page.screenshot(path=str(tmp_png))
            browser.close()
        Image.open(tmp_png).convert("RGB").save(out_jpg, "JPEG", quality=94, optimize=True)
        tmp_png.unlink(missing_ok=True)
        return True
    except Exception as e:
        print(f"[THUMB] Playwright render failed ({e}) — using full-bleed Pillow HUD fallback.", flush=True)
        return False


def build_high_ctr_thumbnail(meta, all_scenes, out_jpg, theme_override: str = ""):
    hero_path = IMG_DIR / "thumbnail_bg.png"
    if not hero_path.exists():
        mid_cand = IMG_DIR / f"scene_{len(all_scenes)//2:03d}.png"
        hero_path = mid_cand if mid_cand.exists() else next(iter(sorted(IMG_DIR.glob("*.png"))), hero_path)
    tc = meta["thumbnail"]
    top_t = tc["top_text"].upper().strip()
    bot_t = tc["bottom_text"].upper().strip()
    theme_name = theme_override or pick_hud_theme(f"{meta.get('title', '')} {top_t} {bot_t}")

    if render_hud_thumbnail_playwright(hero_path, top_t, bot_t, Path(out_jpg), theme_name=theme_name, badge_text=""):
        print(f"[THUMB] Saved {out_jpg} [Playwright-HUD/{theme_name}] from {hero_path.name}", flush=True)
        return

    # Full-bleed Pillow beveled HUD fallback (no dark diagonal slab)
    W, H = 1280, 720
    base = Image.open(hero_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    base = ImageEnhance.Sharpness(ImageEnhance.Color(ImageEnhance.Contrast(base).enhance(1.18)).enhance(1.22)).enhance(1.20)
    canvas = _cover_vignette(base)

    rgb_map = {"cyan": ((0, 229, 255), (14, 96, 134)), "crimson": ((255, 59, 71), (112, 18, 28)), "gold": ((255, 200, 61), (110, 78, 12))}
    fr_rgb, bg_rgb = rgb_map.get(theme_name, rgb_map["cyan"])
    x0, y0, x1, y1, ch = 686, 420, 1246, 688, 24
    pts = [(x0 + ch, y0), (x1 - ch, y0), (x1, y0 + ch), (x1, y1 - ch), (x1 - ch, y1), (x0 + ch, y1), (x0, y1 - ch), (x0, y0 + ch)]
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).polygon(pts, outline=(*fr_rgb, 210), width=14)
    canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(10)))
    panel = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pd = ImageDraw.Draw(panel)
    pd.polygon(pts, fill=(*bg_rgb, 212), outline=(*fr_rgb, 255), width=6)
    ch2 = ch - 6
    pts2 = [(x0 + 12 + ch2, y0 + 12), (x1 - 12 - ch2, y0 + 12), (x1 - 12, y0 + 12 + ch2), (x1 - 12, y1 - 12 - ch2), (x1 - 12 - ch2, y1 - 12), (x0 + 12 + ch2, y1 - 12), (x0 + 12, y1 - 12 - ch2), (x0 + 12, y0 + 12 + ch2)]
    pd.polygon(pts2, outline=(255, 255, 255, 110), width=2)
    canvas = Image.alpha_composite(canvas, panel)
    draw = ImageDraw.Draw(canvas)

    f_top, _ = _fit_cover_font(draw, top_t, 490, 62, 7)
    f_bot, _ = _fit_cover_font(draw, bot_t, 490, 76, 8)
    wt = draw.textbbox((0, 0), top_t, font=f_top, stroke_width=7)[2]
    ht = draw.textbbox((0, 0), top_t, font=f_top, stroke_width=7)[3]
    wb = draw.textbbox((0, 0), bot_t, font=f_bot, stroke_width=8)[2]
    hb = draw.textbbox((0, 0), bot_t, font=f_bot, stroke_width=8)[3]
    cx = (x0 + x1) // 2
    yt = (y0 + y1 - (ht + hb + 14)) // 2
    _cover_text(draw, cx - wt // 2, yt, top_t, f_top, (255, 212, 40), 7)
    _cover_text(draw, cx - wb // 2, yt + ht + 14, bot_t, f_bot, (255, 255, 255), 8)
    canvas.convert("RGB").save(out_jpg, "JPEG", quality=94, optimize=True)
    print(f"[THUMB] Saved {out_jpg} [Pillow-HUD/{theme_name}] from {hero_path.name}", flush=True)


def build_short_thumbnail(meta, out_jpg, hero_override: Path = None, top_override: str = "", bot_override: str = ""):
    hero_path = Path(hero_override) if hero_override and Path(hero_override).exists() else (IMG_DIR / "thumbnail_bg.png")
    if not hero_path.exists():
        hero_path = IMG_DIR / "scene_001.png"
    W, H = 1080, 1920
    src = Image.open(hero_path).convert("RGB")
    bg = ImageEnhance.Brightness(src.resize((W, H), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=22))).enhance(0.45)
    fg_h = int(W * src.height / src.width)
    fg = ImageEnhance.Sharpness(ImageEnhance.Color(ImageEnhance.Contrast(src.resize((W, fg_h), Image.Resampling.LANCZOS)).enhance(1.22)).enhance(1.28)).enhance(1.22)
    fg_y = (H - fg_h) // 2
    bg.paste(fg, (0, fg_y))
    canvas = bg.convert("RGBA")

    # Crisp crimson/gold horizontal comic dividers framing the art
    d = ImageDraw.Draw(canvas)
    d.rectangle([(0, fg_y - 10), (W, fg_y)], fill=(230, 30, 42, 255))
    d.rectangle([(0, fg_y - 14), (W, fg_y - 10)], fill=(255, 200, 61, 255))
    d.rectangle([(0, fg_y + fg_h), (W, fg_y + fg_h + 10)], fill=(230, 30, 42, 255))
    d.rectangle([(0, fg_y + fg_h + 10), (W, fg_y + fg_h + 14)], fill=(255, 200, 61, 255))

    sh = meta.get("shorts", {})
    top_t = (top_override or sh.get("thumb_top", meta["thumbnail"]["top_text"])).upper().strip()
    bot_t = (bot_override or sh.get("thumb_bottom", meta["thumbnail"]["bottom_text"])).upper().strip()
    f_top, _ = _fit_cover_font(d, top_t, 960, 88, 9)
    f_bot, _ = _fit_cover_font(d, bot_t, 980, 102, 10)
    wt = d.textbbox((0, 0), top_t, font=f_top, stroke_width=9)[2]
    wb = d.textbbox((0, 0), bot_t, font=f_bot, stroke_width=10)[2]
    _cover_text(d, (W - wt) // 2, max(160, fg_y - 190), top_t, f_top, (255, 255, 255), 9)
    _cover_text(d, (W - wb) // 2, min(H - 280, fg_y + fg_h + 85), bot_t, f_bot, (255, 46, 58), 10)
    d.rectangle([(0, 0), (W - 1, H - 1)], outline=(255, 200, 61, 255), width=8)
    canvas.convert("RGB").save(out_jpg, "JPEG", quality=95)


def _build_rain_loop(out_mp4: Path, w=1280, h=720, n_frames=90, fps=30):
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


def _build_embers_loop(out_mp4: Path, w=1280, h=720, n_frames=90, fps=30):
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


def _act_grade(ch_num):
    grades = [
        "colorbalance=bs=0.05:bm=0.02:rs=-0.02",
        "colorbalance=rs=0.02:gs=0.01:bs=0.03",
        "colorbalance=rs=0.04:gs=0.02:bs=-0.02",
        "colorbalance=rs=0.05:gs=0.01:bs=-0.03",
        "colorbalance=rm=0.03:bs=0.04",
        "colorbalance=rs=0.06:gs=0.00:bs=0.02",
        "colorbalance=rs=0.03:gs=0.03:bs=-0.01",
        "colorbalance=rs=0.05:gs=0.04:bs=-0.04",
    ]
    return grades[(int(ch_num) - 1) % len(grades)]


def _make_chapter_card(ch_num, ch_title, lang, out_png):
    img = Image.new("RGB", (WIDTH, HEIGHT), (8, 8, 14))
    d = ImageDraw.Draw(img)
    d.rectangle((90, 90, WIDTH - 90, HEIGHT - 90), outline=(220, 42, 48), width=4)
    d.line((WIDTH // 2 - 220, HEIGHT // 2 - 80, WIDTH // 2 + 220, HEIGHT // 2 - 80), fill=(255, 208, 45), width=3)
    d.line((WIDTH // 2 - 220, HEIGHT // 2 + 120, WIDTH // 2 + 220, HEIGHT // 2 + 120), fill=(255, 208, 45), width=3)
    lbl = f"ACT {ch_num}" if lang == "en" else f"CHAPTER {ch_num}"
    lf = _font(44)
    lb = d.textbbox((0, 0), lbl, font=lf)
    d.text(((WIDTH - (lb[2] - lb[0])) // 2, HEIGHT // 2 - 155), lbl, font=lf, fill=(255, 208, 45))
    tf = _fit_font(d, ch_title, WIDTH - 280, 74, 38)
    tb = d.textbbox((0, 0), ch_title, font=tf)
    d.text(((WIDTH - (tb[2] - tb[0])) // 2, HEIGHT // 2 - 30), ch_title, font=tf, fill=(248, 248, 250))
    img.save(out_png, quality=95)
    return out_png


def _fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def render_all_videos(script_data: dict, audio_assets: dict):
    all_scenes = script_data["scenes"]
    v_enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"]
    rain_loop = _build_rain_loop(FX_DIR / "rain_loop.mp4")
    embers_loop = _build_embers_loop(FX_DIR / "embers_loop.mp4")

    def render_clip(img_path, out_mp4, dur, motion, audio_path, sfx_path, fade_in, fade_out, add_sfx, mood, ch_num, wm_text="KahaaniX", amb_path=None):
        frames = max(1, int(round(dur * FPS)))
        sw, sh = 2560, 1440
        if mood in ("action", "impact", "dramatic") and fade_in:
            z = f"min(1.0+0.20*on/{frames},1.20)"
            x, y = "iw/2-(iw/zoom/2)+if(lt(on,12),sin(on*2.3)*8,0)", "ih/2-(ih/zoom/2)+if(lt(on,12),cos(on*2.1)*6,0)"
        elif motion == "zoom_out":
            z, x, y = f"max(1.16-0.16*on/{frames},1.0)", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        elif motion == "pan_left":
            z, x, y = "1.14", f"(iw-iw/zoom)*(1-on/{frames})", f"(ih-ih/zoom)*(0.5-0.15*on/{frames})"
        elif motion == "pan_right":
            z, x, y = "1.14", f"(iw-iw/zoom)*(on/{frames})", f"(ih-ih/zoom)*(0.35+0.15*on/{frames})"
        elif motion == "drift_up":
            z, x, y = f"min(1.04+0.12*on/{frames},1.16)", "iw/2-(iw/zoom/2)", f"(ih-ih/zoom)*(1-on/{frames})"
        elif mood in ("emotional", "tension", "dialogue"):
            z = f"1.06+0.025*sin(on/28.0)+0.05*on/{frames}"
            x, y = "iw/2-(iw/zoom/2)+sin(on/42.0)*6", "ih/2-(ih/zoom/2)+cos(on/36.0)*4"
        else:
            z, x, y = f"min(1.0+0.15*on/{frames},1.15)", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"

        vf_parts = [
            f"[0:v]scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh}",
            f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS}",
            f"eq=contrast=1.06:saturation=1.10,{_act_grade(ch_num)},vignette=PI/5",
            "noise=alls=5:allf=t+u",
        ]
        if mood in ("dramatic", "impact", "action") and add_sfx:
            vf_parts.append("eq=brightness='if(lt(t,0.08),0.45,0)':eval=frame")
        # #5 Subtle top-right channel watermark
        _wm_font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if Path(_wm_font).exists():
            _safe_wm = wm_text.replace("'", "")
            vf_parts.append(
                f"drawtext=fontfile={_wm_font}:text='{_safe_wm}':fontcolor=white@0.55:fontsize=30:"
                "shadowcolor=black@0.65:shadowx=2:shadowy=2:x=w-tw-34:y=28"
            )
        vf_parts.append("format=yuv420p")
        if fade_in:
            vf_parts.append("fade=t=in:st=0:d=0.28")
        if fade_out:
            vf_parts.append(f"fade=t=out:st={max(0.0, dur - 0.28):.2f}:d=0.28")
        vf = ",".join(vf_parts) + "[vout]"

        ltx_hook_mp4 = HOOK_DIR / f"{Path(img_path).stem}.mp4"
        use_ltx = ltx_hook_mp4.exists() and ltx_hook_mp4.stat().st_size > 20_000
        fx_file = rain_loop if mood in ("emotional", "tension") else (embers_loop if mood in ("dramatic", "action", "impact", "climax") else None)

        if use_ltx:
            try:
                hook_dur = min(dur, audio_dur(ltx_hook_mp4))
            except Exception:
                hook_dur = min(dur, 3.0)
            rem_dur = max(0.0, dur - hook_dur)
            if rem_dur > 0.25:
                # Play the AI animated hook ONCE, then smoothly continue on the high-res image with Ken Burns!
                rem_frames = max(1, int(round(rem_dur * FPS)))
                rz = f"min(1.0+0.12*on/{rem_frames},1.12)"
                rx, ry = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
                inputs = ["-i", str(ltx_hook_mp4), "-i", str(img_path), "-i", str(audio_path)]
                aud_idx = 2
                next_idx = 3
                base_vf = (
                    f"[0:v]trim=0:{hook_dur:.3f},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},fps={FPS},setsar=1,setpts=PTS-STARTPTS[hv];"
                    f"[1:v]scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
                    f"zoompan=z='{rz}':x='{rx}':y='{ry}':d={rem_frames}:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1,setpts=PTS-STARTPTS[kv];"
                    f"[hv][kv]concat=n=2:v=1:a=0,eq=contrast=1.06:saturation=1.10,{_act_grade(ch_num)},vignette=PI/5,noise=alls=5:allf=t+u,format=yuv420p"
                )
            else:
                inputs = ["-i", str(ltx_hook_mp4), "-i", str(audio_path)]
                aud_idx = 1
                next_idx = 2
                base_vf = (
                    f"[0:v]trim=0:{dur:.3f},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},fps={FPS},"
                    f"eq=contrast=1.06:saturation=1.10,{_act_grade(ch_num)},vignette=PI/5,noise=alls=5:allf=t+u,format=yuv420p"
                )
            _wm_font_ltx = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if Path(_wm_font_ltx).exists():
                _safe_wm_ltx = wm_text.replace("'", "")
                base_vf += (
                    f",drawtext=fontfile={_wm_font_ltx}:text='{_safe_wm_ltx}':fontcolor=white@0.55:fontsize=30:"
                    "shadowcolor=black@0.65:shadowx=2:shadowy=2:x=w-tw-34:y=28"
                )
            if fade_in:
                base_vf += ",fade=t=in:st=0:d=0.28"
            if fade_out:
                base_vf += f",fade=t=out:st={max(0.0, dur - 0.28):.2f}:d=0.28"
            vf = base_vf + "[vout]"
        else:
            inputs = ["-i", str(img_path), "-i", str(audio_path)]
            aud_idx = 1
            next_idx = 2

        vo_chain = (
            f"[{aud_idx}:a]aresample=44100,"
            "highpass=f=80,lowpass=f=10500,"
            "equalizer=f=220:t=q:w=1.0:g=2.5,"
            "equalizer=f=3200:t=q:w=1.5:g=-2.0,"
            "equalizer=f=7500:t=q:w=1.2:g=1.5,"
            "acompressor=threshold=-19dB:ratio=2.8:attack=12:release=160,"
            "volume=1.10"
        )
        mix_labels = ["[vo]"]
        af_parts = [f"{vo_chain}[vo]"]
        if add_sfx and sfx_path and Path(sfx_path).exists():
            inputs += ["-i", str(sfx_path)]
            wh_idx = next_idx
            next_idx += 1
            sfx_vol = "0.34" if "impact" in str(sfx_path) else ("0.24" if "ring" in str(sfx_path) else "0.28")
            af_parts.append(f"[{wh_idx}:a]aresample=44100,volume={sfx_vol}[wh]")
            mix_labels.append("[wh]")
        if amb_path and Path(amb_path).exists():
            inputs += ["-stream_loop", "-1", "-i", str(amb_path)]
            amb_idx = next_idx
            next_idx += 1
            amb_vol = "0.065" if "rain" in str(amb_path) else ("0.045" if "crowd" in str(amb_path) else "0.035")
            af_parts.append(f"[{amb_idx}:a]aresample=44100,volume={amb_vol}[amb]")
            mix_labels.append("[amb]")
        if len(mix_labels) > 1:
            af = ";".join(af_parts) + f";{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[aout]"
        else:
            af = f"{vo_chain}[aout]"

        fx_idx = next_idx
        if fx_file is not None and fx_file.exists():
            inputs += ["-stream_loop", "-1", "-i", str(fx_file)]
            vf_fx = vf.replace("[vout]", "[vbase]") + f";[{fx_idx}:v]scale={WIDTH}:{HEIGHT},format=yuv420p[vfx];[vbase][vfx]blend=all_mode=screen:all_opacity=0.28[vout]"
        else:
            vf_fx = vf

        subprocess.run(
            ["ffmpeg", "-y", *inputs, "-filter_complex", f"{vf_fx};{af}", "-map", "[vout]", "-map", "[aout]", "-t", f"{dur:.3f}", *v_enc, "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", str(out_mp4)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def build_continuous_bgm(durations, out_bgm_mp3):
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
            seg_p = WORK_DIR / f"bgm_seg_{bi:03d}.mp3"
            fo = max(0.0, bdur - 0.8)
            subprocess.run(
                ["ffmpeg", "-y", "-stream_loop", "-1", "-i", str(audio_assets[mood]), "-t", f"{bdur:.3f}", "-af", f"afade=t=in:st=0:d=0.8,afade=t=out:st={fo:.3f}:d=0.8", "-ar", "44100", "-ac", "2", "-b:a", "128k", str(seg_p)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            seg_files.append(seg_p)

        lst = WORK_DIR / "bgm_list.txt"
        lst.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_files), encoding="utf-8")
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out_bgm_mp3)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for p in seg_files:
            p.unlink(missing_ok=True)
        lst.unlink(missing_ok=True)

    def _pick_scene_ambience(scene: dict):
        """Match subtle room/weather ambience bed to scene visuals & story text."""
        txt = (scene.get("booru_tags", "") + " " + " ".join(l.get("text", "") for l in scene.get("lines_en", []))).lower()
        if any(k in txt for k in ("rain", "storm", "thunder", "drizzle", "umbrella", "monsoon", "wet street")):
            return audio_assets.get("amb_rain")
        if any(k in txt for k in ("auction", "banquet", "gala", "party", "wedding", "crowd", "ballroom", "restaurant", "hall", "guests", "applause")):
            return audio_assets.get("amb_crowd")
        if any(k in txt for k in ("office", "boardroom", "meeting", "mansion", "villa", "corridor", "lobby", "hospital", "room", "interior")):
            return audio_assets.get("amb_room")
        return None

    def _pick_scene_sfx(scene: dict, mood_changed: bool, is_ch_start: bool, idx: int):
        """#7 Select best emotion-matched SFX for the scene."""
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
        """#10 Find the dramatic reveal scene timestamp for a 1.5s silence drop."""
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
            # Fallback: start of the final quarter
            q_idx = int(len(all_scenes) * 0.75)
            best_ts = sum(durations[all_scenes[i]["id"]] for i in range(q_idx))
        return best_ts

    def _pick_smart_short_range(durations: dict, mode: str = "best") -> tuple[int, int]:
        """#17 Pick the most dramatic 35-55s contiguous sequence (hook in first 40%, twist in last 50%)."""
        high_kw = ("slap", "humiliat", "shock", "owner", "chairman", "billionaire", "freeze", "betray", "secret", "reveal", "karma", "sold", "auction", "fired")
        n_sc = len(all_scenes)
        if mode == "hook":
            start_range = range(0, max(1, int(n_sc * 0.40)))
        elif mode == "twist":
            start_range = range(max(0, int(n_sc * 0.50)), n_sc)
        else:
            start_range = range(n_sc)
        best_score = -1.0
        best_range = (start_range.start, min(n_sc - 1, start_range.start))
        for start in start_range:
            total_d = 0.0
            score = 0.0
            end = start
            while end < len(all_scenes):
                d = durations[all_scenes[end]["id"]]
                if total_d + d > 56.0 and total_d >= 28.0:
                    break
                total_d += d
                txt = " ".join(l.get("text", "") for l in all_scenes[end].get("lines_en", [])).lower()
                score += sum(2.0 for k in high_kw if k in txt)
                if all_scenes[end].get("mood") in ("dramatic", "tension"):
                    score += 1.0
                end += 1
            if total_d >= 25.0 and score > best_score:
                best_score = score
                best_range = (start, max(start, end - 1))
        return best_range

    def _devanagari_to_hinglish(txt: str) -> str:
        """Lightweight fallback transliterator if text_hinglish is missing."""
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
                    out.append(c + matras[txt[i]])
                    i += 1
                else:
                    out.append(c + ("a" if i < n and txt[i] in cons else ""))
            elif ch in cons:
                c = cons[ch]
                i += 1
                if i < n and txt[i] in matras:
                    out.append(c + matras[txt[i]])
                    i += 1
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

    def _write_main_srt(selected_scenes, durations, lang, out_srt: Path, start_offset: float = 0.0):
        """Write clean toggleable .srt subtitle track (Hinglish for HI, English for EN) for YouTube API upload."""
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

    def _write_short_ass(selected_scenes, durations, lang, out_ass: Path):
        """#1 Generate bold word/phrase-paced Roman Hinglish (HI) & English (EN) ASS subtitles for 9:16 Shorts."""
        font_name = "DejaVu Sans"
        header = (
            "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: ShortPop,{font_name},62,&H00FFFFFF,&H0000DCFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,2,70,70,340,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )
        def _ass_ts(sec: float) -> str:
            h, rem = divmod(max(0.0, sec), 3600)
            m, s = divmod(rem, 60)
            return f"{int(h)}:{int(m):02d}:{s:05.2f}"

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
            full_txt = " ".join(parts_txt)
            words = full_txt.split()
            if not words:
                t += d
                continue
            # Split into crisp 4-word pop chunks across the scene's exact duration
            chunks = [" ".join(words[i : i + 4]) for i in range(0, len(words), 4)]
            step = d / max(1, len(chunks))
            for ci, ch in enumerate(chunks):
                st = t + ci * step
                en = min(t + d, st + step)
                _hl = {
                    "billionaire", "millionaire", "crore", "lakh", "ceo", "boss", "owner",
                    "betrayed", "fired", "intern", "karma", "revenge", "secret", "shocked",
                    "truth", "exposed", "twist", "company", "rich", "poor", "manager",
                }
                _parts = []
                for _w in ch.replace("{", "(").replace("}", ")").split():
                    _cw = re.sub(r"[^a-zA-Z0-9$₹]", "", _w).lower()
                    if _cw in _hl or any(c.isdigit() for c in _w) or "$" in _w or "₹" in _w:
                        _parts.append(r"{\c&H0038DEFF&}" + _w + r"{\c&H00FFFFFF&}")
                    else:
                        _parts.append(_w)
                safe_ch = " ".join(_parts)
                events.append(f"Dialogue: 0,{_ass_ts(st)},{_ass_ts(en)},ShortPop,,0,0,0,,{safe_ch}")
            t += d
        out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")

    for lang in LANGUAGES:
        t_lang = time.time()
        print(f"\n================ RENDERING {lang.upper()} VIDEO ================", flush=True)
        durations = json.loads((WORK_DIR / f"durations_{lang}.json").read_text(encoding="utf-8"))
        lang_clip_dir = CLIP_DIR / lang
        lang_clip_dir.mkdir(parents=True, exist_ok=True)
        meta = script_data[f"meta_{lang}"]
        wm_text = CHANNEL_NAME if lang == "hi" else "StoryVerseX"

        # No black ACT / CHAPTER cards — jump straight into Scene 1!
        jobs, chapters, cursor = [], [], 0.0
        for idx, s in enumerate(all_scenes):
            ch_title = s[f"chapter_{lang}"]
            is_ch_start = (idx == 0) or (s["chapter_num"] != all_scenes[idx - 1]["chapter_num"])
            mood_changed = (idx > 0) and (s.get("mood") != all_scenes[idx - 1].get("mood"))
            if is_ch_start:
                chapters.append((cursor, ch_title))

            sfx_p = _pick_scene_sfx(s, mood_changed, is_ch_start, idx)
            amb_p = _pick_scene_ambience(s)
            out_mp4 = lang_clip_dir / f"{idx+1:03d}_{s['id']}.mp4"
            dur = durations[s["id"]]
            # #2 Smooth 0.28s crossfade dissolve on every scene boundary
            jobs.append((IMG_DIR / f"{s['id']}.png", out_mp4, dur, s.get("motion", "zoom_in"), AUDIO_DIR / lang / f"{s['id']}.mp3", sfx_p, True, True, sfx_p is not None, s.get("mood", "dramatic"), s["chapter_num"], wm_text, amb_p))
            cursor += dur

        done = 0
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(render_clip, *j) for j in jobs]
            for f in as_completed(futs):
                f.result()
                done += 1
                if done == 1 or done % 10 == 0 or done == len(jobs):
                    print(f"  [{lang.upper()}] {done}/{len(jobs)} clips rendered ({(time.time()-t_lang)/60:.1f}m elapsed)", flush=True)

        # Start directly at Scene 1 (4.5s text-only cold-open card removed)
        cold_open_sec = 0.0
        concat_entries = [f"file '{Path(j[1]).as_posix()}'" for j in jobs]
        concat_txt = WORK_DIR / f"concat_{lang}.txt"
        concat_txt.write_text("\n".join(concat_entries), encoding="utf-8")
        voice_mp4 = WORK_DIR / f"{EPISODE_SLUG}_{lang}_voice.mp4"
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(voice_mp4)], check=True)

        bgm_full = WORK_DIR / f"bgm_full_{lang}.mp3"
        build_continuous_bgm(durations, bgm_full)

        # #10 Dramatic 1.5s silence drop right before the major twist/reveal
        twist_ts = _find_twist_timestamp(durations)
        silence_filt = f",volume=enable='between(t,{max(0.0, twist_ts):.2f},{twist_ts+1.5:.2f})':volume=0" if twist_ts > 5.0 else ""
        if silence_filt:
            print(f"  [{lang.upper()}] #10 Dramatic silence drop set at {_fmt_ts(twist_ts)}", flush=True)

        final_mp4 = OUT_DIR / f"{EPISODE_SLUG}_{lang}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-fflags", "+genpts", "-i", str(voice_mp4), "-i", str(bgm_full),
                "-filter_complex", f"[0:a]asetpts=PTS-STARTPTS,asplit=2[vo_sc][vo_mix];[1:a]asetpts=PTS-STARTPTS,volume=0.16{silence_filt}[bg_raw];[bg_raw][vo_sc]sidechaincompress=threshold=0.04:ratio=6:attack=80:release=450[bg_duck];[vo_mix][bg_duck]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]",
                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", str(final_mp4),
            ],
            check=True,
        )
        voice_mp4.unlink(missing_ok=True)
        bgm_full.unlink(missing_ok=True)
        shutil.rmtree(lang_clip_dir, ignore_errors=True)

        # Feature #4: 2 distinct Shorts (Hook Short + Twist Short), offset by cold_open_sec
        def _render_short_variant(mode_name: str, out_name: str) -> tuple[float, int]:
            s_i, e_i = _pick_smart_short_range(durations, mode=mode_name)
            st_ts = cold_open_sec + sum(durations[all_scenes[i]["id"]] for i in range(s_i))
            sc_slice = all_scenes[s_i : e_i + 1]
            s_dur = sum(durations[s["id"]] for s in sc_slice)
            print(f"  [{lang.upper()}] Short ({mode_name}): scenes {s_i+1}-{e_i+1} ({s_dur:.1f}s @ {_fmt_ts(st_ts)})", flush=True)
            s_ass = CARD_DIR / f"short_{lang}_{mode_name}.ass"
            _write_short_ass(sc_slice, durations, lang, s_ass)
            _a_esc = s_ass.as_posix().replace(":", "\\:")
            # 2.5s top badge on Twist Short so viewers immediately tell it apart from Hook Short
            badge_vf = ""
            _bfont = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if mode_name == "twist" and Path(_bfont).exists():
                btxt = "ASLI TWIST!" if lang == "hi" else "THE REVEAL"
                badge_vf = (
                    f",drawbox=x=(w-560)/2:y=190:w=560:h=96:color=#C81E2B@0.92:t=fill:enable='between(t,0,2.5)'"
                    f",drawbox=x=(w-560)/2:y=190:w=560:h=96:color=#FFC83D@1.0:t=5:enable='between(t,0,2.5)'"
                    f",drawtext=fontfile={_bfont}:text='{btxt}':fontcolor=#FFFFFF:fontsize=50:"
                    f"shadowcolor=black@0.8:shadowx=2:shadowy=2:x=(w-tw)/2:y=214:enable='between(t,0,2.5)'"
                )
            _svf = (
                "[0:v]split=2[bg][fg];"
                "[bg]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=12:4,eq=brightness=-0.12:saturation=0.9,scale=1080:1920[bgb];"
                "[fg]scale=1080:-2[fgs];"
                f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,ass='{_a_esc}'{badge_vf},format=yuv420p"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{st_ts:.2f}", "-i", str(final_mp4), "-t", f"{s_dur:.2f}", "-filter_complex", _svf, *v_enc, "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "128k", str(OUT_DIR / out_name)],
                check=True,
            )
            return s_dur, s_i

        short_dur, _ = _render_short_variant("hook", f"{EPISODE_SLUG}_{lang}_short.mp4")
        twist_short_dur, twist_start_i = _render_short_variant("twist", f"{EPISODE_SLUG}_{lang}_twist_short.mp4")
        print(f"  [{lang.upper()}] Rendered 2 Shorts: Hook={short_dur:.1f}s | Twist={twist_short_dur:.1f}s", flush=True)

        # Toggleable YouTube closed-caption .srt track (shifted by cold_open_sec)
        _write_main_srt(all_scenes, durations, lang, OUT_DIR / f"subtitles_{lang}.srt", start_offset=cold_open_sec)

        # Main A/B thumbnails: 2 distinct HUD themes (Variant A = primary, Variant B = alternate)
        tc_meta = meta["thumbnail"]
        prim_theme = pick_hud_theme(f"{meta.get('title', '')} {tc_meta['top_text']} {tc_meta['bottom_text']}")
        alt_theme_map = {"cyan": "gold", "gold": "crimson", "crimson": "cyan"}
        alt_theme = alt_theme_map.get(prim_theme, "gold")
        build_high_ctr_thumbnail(meta, all_scenes, OUT_DIR / f"thumbnail_{lang}.jpg", theme_override=prim_theme)
        build_high_ctr_thumbnail(meta, all_scenes, OUT_DIR / f"thumbnail_{lang}_b.jpg", theme_override=alt_theme)

        # Distinct thumbnails for Hook Short vs Twist Short (Twist uses climax scene + reveal badge text)
        build_short_thumbnail(meta, OUT_DIR / f"thumbnail_{lang}_short.jpg")
        twist_hero = IMG_DIR / f"{all_scenes[min(len(all_scenes)-1, twist_start_i)]['id']}.png"
        build_short_thumbnail(
            meta,
            OUT_DIR / f"thumbnail_{lang}_twist_short.jpg",
            hero_override=twist_hero,
            top_override=("ASLI TWIST!" if lang == "hi" else "THE REVEAL!"),
            bot_override=meta["thumbnail"]["bottom_text"],
        )

        ch_txt = "\n".join(f"{_fmt_ts(ts)} {nm}" for ts, nm in chapters)
        main_tags_str = _pack_tags(
            meta.get("tags", []),
            ["hindi story" if lang == "hi" else "english story", "emotional story", "family betrayal", "hidden identity", "karma story", "plot twist", "manhwa recap", "kahaanix"],
            490,
        )
        _clean_main = [re.sub(r"[^a-z0-9]", "", x.strip().lower()) for x in main_tags_str.split(",") if x.strip()]
        main_hashtags = " ".join(f"#{t}" for t in _clean_main if t)[:240]
        main_hashtags = " ".join(main_hashtags.split()[:10])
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
        (OUT_DIR / f"youtube_meta_{lang}.txt").write_text(meta_txt, encoding="utf-8")

        sh_meta = meta.get("shorts", {})
        sh_title = sh_meta.get("title", f"{meta['title'][:58]} #shorts")
        sh_desc = sh_meta.get("description", f"{meta['description']}\n\nWatch the full episode on {CHANNEL_NAME}! #shorts")
        sh_tags_str = _pack_tags(
            sh_meta.get("tags", meta.get("tags", [])[:10] + ["shorts"]),
            ["shorts", "youtube shorts", "emotional story", "family betrayal", "plot twist", "karma story", "kahaanix"],
            490,
        )
        _clean_sh = [re.sub(r"[^a-z0-9]", "", x.strip().lower()) for x in sh_tags_str.split(",") if x.strip()]
        sh_hashtags = " ".join(f"#{t}" for t in _clean_sh if t)[:240]
        sh_hashtags = " ".join(sh_hashtags.split()[:10])
        shorts_meta_txt = (
            f"SHORTS TITLE:\n{sh_title}\n\n"
            f"SHORTS DESCRIPTION:\n{sh_desc}\n\n"
            f"Disclaimer: This is an original AI-generated fictional story created for entertainment.\n\n"
            f"{sh_hashtags}\n\n"
            f"SHORTS TAGS:\n{sh_tags_str}\n\n"
            f"PINNED COMMENT:\n" + ("Poori kahani dekhne ke liye neeche Related Video link par tap karein! 👇" if lang == "hi" else "Tap the Related Video link below to watch the full story! 👇") + "\n"
        )
        (OUT_DIR / f"youtube_shorts_meta_{lang}.txt").write_text(shorts_meta_txt, encoding="utf-8")
        tw_title = (re.sub(r"\s*#shorts\s*$", "", sh_title, flags=re.IGNORECASE)[:75].strip() + " | TWIST #shorts")[:100]
        twist_meta_txt = shorts_meta_txt.replace(f"SHORTS TITLE:\n{sh_title}", f"SHORTS TITLE:\n{tw_title}", 1)
        (OUT_DIR / f"youtube_twist_shorts_meta_{lang}.txt").write_text(twist_meta_txt, encoding="utf-8")
        print(f"[{lang.upper()}] DONE -> {final_mp4.name} ({cursor/60:.1f} min | Short: {short_dur:.1f}s)", flush=True)


# ==============================================================================
# 7. YOUTUBE AUTO-UPLOAD (OPTIONAL — SKIPS SAFELY IF TOKENS NOT SET)
# ==============================================================================
SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube"]


def _parse_meta(meta_path: Path, is_short: bool = False) -> dict:
    raw = meta_path.read_text(encoding="utf-8")

    def sec(name):
        m = re.search(rf"(?:^|\n){name}(?:\s*\([^)]*\))?:\s*\n([\s\S]*?)(?=\n[A-Z ]+(?:\s*\([^)]*\))?:\s*\n|\Z)", raw)
        return m.group(1).strip() if m else ""

    if is_short:
        title = sec("SHORTS TITLE") or sec("TITLE")
        desc = sec("SHORTS DESCRIPTION") or sec("DESCRIPTION")
        tags_raw = sec("SHORTS TAGS") or sec("TAGS")
    else:
        title = sec("TITLE")
        desc = sec("DESCRIPTION")
        ch = sec("CHAPTERS")
        if ch:
            desc = f"{desc}\n\nCHAPTERS:\n{ch}"
        tags_raw = sec("TAGS")

    tags = []
    for t in [re.sub(r"[<>]", "", x).strip() for x in tags_raw.split(",") if x.strip()]:
        if not t or len(t) > 30:
            continue
        if _yt_quoted_len(tags + [t]) > 490:
            break
        tags.append(t)
    # Only append hashtags if description does not already include a hashtag block (max 12 unique)
    if not re.search(r"(?:^|\s)#[a-zA-Z0-9_]+", desc):
        ht_list, seen_ht = [], set()
        for t in tags:
            slug = re.sub(r"[^a-zA-Z0-9]+", "", t).lower()
            if slug and slug not in seen_ht:
                seen_ht.add(slug)
                ht_list.append(f"#{slug}")
            if len(ht_list) >= 12:
                break
        if ht_list:
            desc = f"{desc}\n\n{' '.join(ht_list)}"
    return {"title": title[:100].strip(), "description": desc[:4900], "tags": tags}


def _upload_video(yt, mp4: Path, thumb: Path, meta: dict, lang: str, is_short: bool = False, publish_at_iso: str = ""):
    status = {"privacyStatus": UPLOAD_PRIVACY, "selfDeclaredMadeForKids": False}
    if publish_at_iso and UPLOAD_PRIVACY == "public":
        status["privacyStatus"] = "private"  # Required by YouTube API when using publishAt
        status["publishAt"] = publish_at_iso
    body = {
        "snippet": {
            "title": meta["title"],
            "description": meta["description"],
            "tags": meta["tags"],
            "categoryId": "24",
            "defaultAudioLanguage": lang,
            "defaultLanguage": lang,
        },
        "status": status,
    }
    req = yt.videos().insert(part="snippet,status", body=body, media_body=MediaFileUpload(str(mp4), chunksize=8 * 1024 * 1024, resumable=True))
    sched_note = f" (scheduled public at {publish_at_iso})" if "publishAt" in status else f" ({status['privacyStatus']})"
    print(f"[{lang.upper()}] Uploading {mp4.name}{sched_note} -> {meta['title']}", flush=True)
    resp = None
    while resp is None:
        st, resp = req.next_chunk()
        if st:
            print(f"  {int(st.progress()*100)}%", flush=True)
    vid = resp["id"]
    print(f"  Uploaded: https://youtu.be/{vid}", flush=True)
    if thumb.exists():
        try:
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(thumb))).execute()
            print(f"  Thumbnail set: {thumb.name}", flush=True)
        except Exception as e:
            print(f"  (Thumbnail skipped: {e})", flush=True)
    return vid


_KX_POWER_WORDS = {
    "billionaire", "secret", "revenge", "betrayed", "fired", "intern", "ceo",
    "owner", "shocked", "karma", "millionaire", "hidden", "truth", "exposed",
    "bought", "company", "boss", "manager", "rich", "poor", "twist", "dead",
}


def _score_kx_title(title: str) -> float:
    low = title.lower()
    words = set(re.findall(r"[a-z0-9]+", low))
    sc = 0.0
    if 45 <= len(title) <= 82:
        sc += 3.0
    elif len(title) <= 98:
        sc += 1.5
    if re.search(r"\d", title):
        sc += 2.0
    if any(ch in title for ch in ("!", "?")):
        sc += 1.0
    sc += min(4.0, len(words & _KX_POWER_WORDS) * 1.1)
    return round(sc, 2)


def _auto_select_title(base_title: str, lang: str, is_short: bool) -> tuple[str, list[dict]]:
    clean = " ".join(base_title.strip().split())
    if is_short:
        return clean, [{"text": clean, "score": _score_kx_title(clean)}]
    low = clean.lower()
    cands = [clean]
    # Keep titles crisp (<= 70 chars) and avoid duplicating words already in Gemini's CTR-picked title
    if lang == "en":
        short_hooks = [(" | Full Story", "story"), (" | Karma!", "karma"), (" (Twist!)", "twist")]
    else:
        short_hooks = [(" | Full Story", "story"), (" | Karma!", "karma"), (" | Asli Sach!", "sach")]
    for suffix, kw in short_hooks:
        if kw not in low and len(clean) + len(suffix) <= 70:
            cands.append(f"{clean}{suffix}")
            break
    if len(cands) == 1:
        # Clean word-boundary shortened Variant B if base title is already near/over 70 chars
        if not clean.endswith("!") and not clean.endswith("?") and len(clean) <= 69:
            cands.append(f"{clean}!")
    # Variant A = Gemini's clean CTR-picked title first; keep alternative as Variant B for A/B testing
    scored = [{"text": c, "score": _score_kx_title(c)} for c in cands]
    return scored[0]["text"], scored


def _ensure_playlist(yt, title: str, description: str = "") -> str | None:
    resp = yt.playlists().list(part="snippet", mine=True, maxResults=50).execute()
    for item in resp.get("items", []):
        if item.get("snippet", {}).get("title", "").strip().lower() == title.strip().lower():
            return item["id"]
    created = yt.playlists().insert(
        part="snippet,status",
        body={
            "snippet": {"title": title[:150], "description": description[:5000]},
            "status": {"privacyStatus": "public"},
        },
    ).execute()
    return created.get("id")


def _add_to_playlist(yt, playlist_id: str, video_id: str) -> None:
    try:
        existing = yt.playlistItems().list(
            part="contentDetails",
            playlistId=playlist_id,
            videoId=video_id,
            maxResults=1,
        ).execute()
    except Exception:
        existing = {}
    if existing.get("items"):
        print(f"  Already in playlist ({playlist_id}), skipping duplicate insert.", flush=True)
        return
    try:
        yt.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id},
                }
            },
        ).execute()
    except Exception as e:
        if "409" in str(e) or "already exists" in str(e).lower():
            print(f"  Already in playlist ({playlist_id}) [409], ok.", flush=True)
            return
        raise


def _upload_captions(yt, video_id: str, srt_path: Path, lang: str):
    if not srt_path.exists():
        return
    try:
        cap_name = "Hinglish" if lang == "hi" else "English"
        body = {
            "snippet": {
                "videoId": video_id,
                "language": lang,
                "name": cap_name,
                "isDraft": False,
            }
        }
        yt.captions().insert(
            part="snippet",
            body=body,
            media_body=MediaFileUpload(str(srt_path), mimetype="application/octet-stream", resumable=False),
        ).execute()
        print(f"  Captions uploaded: {srt_path.name} ({cap_name})", flush=True)
    except Exception as e:
        print(f"  (Captions skipped: {e})", flush=True)


def upload_all_videos():
    links_log = []
    ab_summary = {}
    for lang, secret_name in (("hi", "YT_TOKEN_HI"), ("en", "YT_TOKEN_EN")):
        raw_tok = get_secret(secret_name)
        if not raw_tok:
            print(f"[{lang.upper()}] Secret {secret_name} not set — skipping upload.")
            continue
        tok_info = json.loads(raw_tok)
        creds = Credentials.from_authorized_user_info(tok_info, scopes=tok_info.get("scopes"))
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
        yt = build("youtube", "v3", credentials=creds)

        main_vid = None
        now_utc = datetime.now(timezone.utc)
        upload_plan = (
            (False, "Main", f"{EPISODE_SLUG}_{lang}.mp4", f"youtube_meta_{lang}.txt", f"thumbnail_{lang}.jpg", ""),
            (True, "Hook Short", f"{EPISODE_SLUG}_{lang}_short.mp4", f"youtube_shorts_meta_{lang}.txt", f"thumbnail_{lang}_short.jpg", (now_utc + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")),
            (True, "Twist Short", f"{EPISODE_SLUG}_{lang}_twist_short.mp4", f"youtube_twist_shorts_meta_{lang}.txt", f"thumbnail_{lang}_twist_short.jpg", (now_utc + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")),
        )
        for is_short, role_label, mp4_name, meta_name, thumb_name, pub_iso in upload_plan:
            mp4, meta_p, thumb = OUT_DIR / mp4_name, OUT_DIR / meta_name, OUT_DIR / thumb_name
            if mp4.exists() and meta_p.exists():
                meta = _parse_meta(meta_p, is_short)
                # Prefer Gemini's genuine 2nd distinct title_candidate from TITLE_B section for A/B testing
                gemini_title_b = ""
                if not is_short:
                    raw_meta_txt = meta_p.read_text(encoding="utf-8")
                    mb = re.search(r"(?:^|\n)ALT TITLE:\s*\n([^\n]+)", raw_meta_txt)
                    if mb:
                        gemini_title_b = mb.group(1).strip()
                best_title, ranked = _auto_select_title(meta["title"], lang, is_short)
                if not is_short and gemini_title_b and gemini_title_b.lower() != meta["title"].lower():
                    title_a = meta["title"][:100]
                    title_b = gemini_title_b[:100]
                    ranked = [{"text": title_a, "score": _score_kx_title(title_a)}, {"text": title_b, "score": _score_kx_title(title_b)}]
                else:
                    title_a = best_title[:100]
                    title_b = ranked[1]["text"][:100] if len(ranked) > 1 else ""
                if not is_short:
                    ab_summary[f"{lang}_titles"] = ranked
                meta["title"] = title_a
                if is_short and main_vid:
                    main_url = f"https://youtu.be/{main_vid}"
                    link_line = (
                        f"Poori kahani dekhein: {main_url}"
                        if lang == "hi"
                        else f"Watch the full story: {main_url}"
                    )
                    meta["description"] = f"{link_line}\n\n{meta['description']}"[:4900]
                use_sched = pub_iso if UPLOAD_PRIVACY == "public" else ""
                vid = _upload_video(yt, mp4, thumb, meta, lang, is_short=is_short, publish_at_iso=use_sched)
                sched_tag = f" (sched {use_sched[11:16]}Z)" if use_sched else ""
                links_log.append(f"{lang.upper()} {role_label}{sched_tag}: https://youtu.be/{vid}")
                # Auto-assign ONLY long videos (not Shorts) to channel playlist
                if not is_short:
                    pl_name = "KahaaniX Hindi Stories" if lang == "hi" else "StoryVerseX Stories"
                    try:
                        pid = _ensure_playlist(yt, pl_name, f"Auto-curated {pl_name}")
                        if pid:
                            _add_to_playlist(yt, pid, vid)
                            print(f"  Added to playlist: {pl_name}", flush=True)
                    except Exception as e:
                        print(f"  (Playlist skipped: {e})", flush=True)
                if not is_short:
                    main_vid = vid
                    _upload_captions(yt, vid, OUT_DIR / f"subtitles_{lang}.srt", lang)
                    # Register real A/B test (distinct title + distinct HUD thumbnail themes)
                    if title_b:
                        try:
                            from ab_tester import register_test
                            ab_dir = Path("ab_thumbs")
                            ab_dir.mkdir(exist_ok=True)
                            tb_src = OUT_DIR / f"thumbnail_{lang}_b.jpg"
                            ta_copy = ab_dir / f"{vid}_a.jpg"
                            tb_copy = ab_dir / f"{vid}_b.jpg"
                            if thumb.exists():
                                shutil.copy2(thumb, ta_copy)
                            if tb_src.exists():
                                shutil.copy2(tb_src, tb_copy)
                            register_test(
                                Path("ab_tests.json"),
                                vid,
                                lang,
                                title_a,
                                title_b,
                                str(ta_copy) if ta_copy.exists() else "",
                                str(tb_copy) if tb_copy.exists() else "",
                            )
                        except Exception as e:
                            print(f"  (A/B register skipped: {e})", flush=True)

    if ab_summary:
        (OUT_DIR / "ab_variants.json").write_text(json.dumps(ab_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if links_log:
        Path("upload_links.txt").write_text("\n".join(links_log) + "\n", encoding="utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary and (links_log or ab_summary):
        with open(step_summary, "a", encoding="utf-8") as sf:
            sf.write(f"## KahaaniX — {EPISODE_SLUG}\n")
            for ln in links_log:
                sf.write(f"- **{ln}**\n")
            if ab_summary:
                sf.write("\n### Auto-Selected A/B Titles\n```json\n" + json.dumps(ab_summary, indent=2, ensure_ascii=False) + "\n```\n")


def main():
    resolve_episode()
    script_data = generate_script()
    audio_assets = prepare_audio_assets()
    generate_all_images(script_data)
    asyncio.run(generate_all_tts(script_data))
    render_all_videos(script_data, audio_assets)
    upload_all_videos()
    mark_episode_done()
    print("\nALL DONE! Output folder:", OUT_DIR)


if __name__ == "__main__":
    main()
