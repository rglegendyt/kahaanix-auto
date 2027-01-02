"""Bilingual (Hindi + English) script blueprint & chapter writer using Gemini API."""
import json
import random
import re
import time
from pathlib import Path

from google import genai
from google.genai import types

from .config import STYLE_TAGS, EpisodeConfig, extract_json, get_secret


def load_shared_winning_trends() -> str:
    try:
        local_p = Path("winning_trends.json")
        if not local_p.exists():
            return ""
        doc = json.loads(local_p.read_text(encoding="utf-8"))
        hi_kws = [str(k).strip() for k in (doc.get("winning_keywords_hi") or []) if str(k).strip()][:4]
        en_kws = [str(k).strip() for k in (doc.get("winning_keywords_en") or []) if str(k).strip()][:4]
        if (hi_kws or en_kws) and random.random() < 0.40:
            parts = []
            if hi_kws:
                parts.append(f"Hindi (meta_hi/lines_hi) optional inspiration: {', '.join(hi_kws)}")
            if en_kws:
                parts.append(f"English (meta_en/lines_en) optional inspiration: {', '.join(en_kws)}")
            return "\nAudience data (use only if natural, never stuff keywords) — " + "; ".join(parts) + ".\n"
    except Exception:
        pass
    return ""


def _pick_best_title(meta_obj: dict, lang: str) -> str:
    cands = []
    raw_list = meta_obj.get("title_candidates") or []
    for t in list(raw_list) + [meta_obj.get("title", "")]:
        ts = " ".join(str(t).strip().split())
        if ts and ts not in cands:
            cands.append(ts)
    if not cands:
        return meta_obj.get("title", "")

    power_hi = (
        "saal", "maalik", "raaz", "crore", "lakh", "nikala", "badla", "karma",
        "shocked", "owner", "chairman", "billionaire", "secret", "revealed",
        "auction", "fired", "betray", "bought", "return", "haveli", "bungalow",
        "bhikari", "baap",
    )
    power_en = (
        "owner", "chairman", "billionaire", "secret", "revealed", "karma",
        "shocked", "fired", "abandoned", "bought", "empire", "betray", "auction",
        "years", "later", "returns", "truth", "million", "revenge", "humiliat",
    )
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
        if any(ch in title for ch in (":", ",", "—", "-")):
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


def _detect_character_lock(booru_tags: str, char_tags: dict) -> str:
    """Append exact outfit/hair lock tags when a role appears (helps Cloudflare without seeds)."""
    low = (booru_tags or "").lower()
    if any(t in low for t in ("no humans", "empty ", "establishing", "skyline", "exterior")):
        return ""
    if "1girl" in low or "woman" in low or "female" in low:
        return str(char_tags.get("female") or "").strip()
    if "older" in low or "middle-aged" in low or "grey" in low or "father" in low or "elderly" in low:
        return str(char_tags.get("father") or "").strip()
    if any(k in low for k in ("smug", "arrogant", "villain", "wine red", "mocking")):
        return str(char_tags.get("villain") or "").strip()
    if "1boy" in low or "1man" in low or "man" in low or "protagonist" in low:
        return str(char_tags.get("male_lead") or "").strip()
    return ""


def generate_script(cfg: EpisodeConfig) -> dict:
    script_path = cfg.work_dir / "script.json"
    if script_path.exists() and script_path.stat().st_size > 500:
        print(f"Loaded cached script: {script_path}")
        return json.loads(script_path.read_text(encoding="utf-8"))

    api_keys = [(k, get_secret(k)) for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2") if get_secret(k)]
    assert api_keys, "GEMINI_API_KEY secret is required!"
    clients = [(name, genai.Client(api_key=key)) for name, key in api_keys]
    key_idx = 0
    dead_models: set[str] = set()
    model_503_hits: dict[str, int] = {}

    def gen_json(prompt: str, retries_per_key: int = 2, max_rounds: int = 6):
        nonlocal key_idx
        last_err = None
        models_to_try = [cfg.gemini_model] + [m for m in cfg.fallback_models if m != cfg.gemini_model]
        for round_idx in range(1, max_rounds + 1):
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
                            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.8),
                        )
                        model_503_hits[model_name] = 0
                        return extract_json(r.text)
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
                wait = min(40, 8 * (2 ** (round_idx - 1))) + random.uniform(0, 5)
                print(f"  [Gemini] All live models busy (round {round_idx}/{max_rounds}) — backing off {wait:.1f}s (exp+jitter)...", flush=True)
                time.sleep(wait)
        raise RuntimeError(f"Gemini JSON generation failed on all keys/models: {last_err}")

    trends_hint = load_shared_winning_trends()
    plan_prompt = f"""
You are a viral YouTube storytelling writer and packaging strategist (emotional family betrayal, hidden identity, comeback, karma payoff).
Create a complete bilingual (Hinglish + English) blueprint for: "{cfg.story_idea}"{trends_hint}
Return ONLY valid JSON:
{{
  "meta_hi": {{
    "title": "Curiosity-gap Hinglish title in Roman script (max 70 chars)",
    "title_candidates": ["Option 1 (<=70 chars)", "Option 2 (<=70 chars)", "Option 3 (<=70 chars)"],
    "description": "3-line gripping Hinglish description in Roman script with question CTA",
    "tags": ["15 lowercase Hinglish/Hindi search tags"],
    "thumbnail": {{
      "top_text": "SHORT PUNCHY HOOK IN ROMAN HINGLISH (MAX 3 WORDS)",
      "bottom_text": "SHOCKING PAYOFF IN ROMAN HINGLISH (MAX 4 WORDS)",
      "alt_top_text": "DIFFERENT HOOK ANGLE FOR A/B VARIANT B (MAX 3 WORDS, NOT SAME AS top_text)",
      "alt_bottom_text": "DIFFERENT PAYOFF FOR A/B VARIANT B (MAX 4 WORDS, NOT SAME AS bottom_text)"
    }},
    "shorts": {{
      "title": "Viral Hinglish Shorts title under 65 chars ending with #shorts",
      "description": "2-line cliffhanger Hinglish teaser telling viewers to watch the full video on the channel + 5 hashtags including #shorts #hindistory #kahani",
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
      "bottom_text": "SHOCKING PAYOFF IN ENGLISH (MAX 4 WORDS)",
      "alt_top_text": "DIFFERENT HOOK ANGLE FOR A/B VARIANT B (MAX 3 WORDS, NOT SAME AS top_text)",
      "alt_bottom_text": "DIFFERENT PAYOFF FOR A/B VARIANT B (MAX 4 WORDS, NOT SAME AS bottom_text)"
    }},
    "shorts": {{
      "title": "Viral English Shorts title under 65 chars ending with #shorts",
      "description": "2-line cliffhanger English teaser telling viewers to watch the full story on the channel + 5 hashtags including #shorts #storytime #drama",
      "tags": ["12 lowercase English shorts tags including shorts"],
      "thumb_top": "MAX 3 WORDS IN ENGLISH",
      "thumb_bottom": "MAX 3 WORDS IN ENGLISH"
    }}
  }},
  "company_name_hi": "One locked fictional Indian conglomerate name (e.g., Rathore Group)",
  "company_name_en": "One locked fictional Western/global conglomerate name (e.g., Sterling Holdings)",
  "character_names_hi": {{
    "male_lead": "One realistic Indian male name",
    "female": "One realistic Indian female name",
    "villain": "One realistic Indian male villain name",
    "father": "One realistic older Indian male name"
  }},
  "character_names_en": {{
    "male_lead": "One realistic English/Western male name",
    "female": "One realistic English/Western female name",
    "villain": "One realistic English/Western male villain name",
    "father": "One realistic older English/Western male name"
  }},
  "setting_hi": "Realistic Indian city/location name",
  "setting_en": "Realistic Western/global city/location name",
  "thumbnail_booru_tags": "Vivid 16:9 anime/manhwa thumbnail prompt tailored specifically to STORY_IDEA: intense close-up portrait of calm protagonist on LEFT third looking sharply at camera in dramatic rim lighting, story-matching background across RIGHT two-thirds with dark open bottom-right corner for a title box, single frame, zero text, no speech bubbles",
  "character_tags": {{
    "male_lead": "1boy, solo, exact fixed hair color and style, exact eye color, exact outfit garment and color (NO proper names)",
    "female": "1girl, solo, exact fixed hair color and style, exact eye color, exact dress or suit color (NO proper names)",
    "villain": "1boy, solo, exact fixed slicked hair color, arrogant smirk, exact contrasting suit color (NO proper names)",
    "father": "1man, solo, exact fixed greying hair, glasses, exact dark formal suit color (NO proper names)"
  }},
  "chapters": [{{"number": 1, "title_hi": "Chapter 1: ...", "title_en": "Chapter 1: ...", "beats": "Detailed beats + mini-cliffhanger"}}]
}}
Exactly {cfg.chapters} chapters. Make Chapter 1 start with a 15-second cold-open flash-forward hook!
"""
    plan = gen_json(plan_prompt)

    def _fmt_usd(val_m: float) -> str:
        if val_m >= 1000:
            b = val_m / 1000.0
            return f"${b:.1f}B".replace(".0B", "B")
        return f"${max(1, int(round(val_m)))}M"

    def _sanitize_meta_currency(obj, lang: str):
        if isinstance(obj, list):
            return [_sanitize_meta_currency(x, lang) for x in obj]
        if isinstance(obj, dict):
            return {k: _sanitize_meta_currency(v, lang) for k, v in obj.items()}
        if not isinstance(obj, str):
            return obj
        s = obj
        if lang == "hi":
            # Convert leaked USD amounts inside HI packaging into ₹ crore/lakh
            def _usd_to_inr(m):
                num = float(m.group(1).replace(",", ""))
                unit = (m.group(2) or "").lower()
                if unit.startswith("b"):
                    return f"₹{int(round(num * 8000)):,} Crore"
                if unit.startswith("m"):
                    return f"₹{max(1, int(round(num * 8))):,} Crore"
                if unit.startswith("k"):
                    return f"₹{max(1, int(round(num * 0.8))):,} Lakh"
                return f"₹{int(round(num * 83)):,}"
            s = re.sub(r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*(billion|million|bn|mn|b|m|k)?\b", _usd_to_inr, s, flags=re.I)
            s = re.sub(r"\bUSD\b", "INR", s, flags=re.I)
        else:
            # Convert leaked INR amounts inside EN packaging into USD
            def _inr_to_usd(m):
                num = float(m.group(1).replace(",", ""))
                unit = (m.group(2) or "").lower()
                if unit.startswith("cr"):
                    return _fmt_usd(num * 0.12)
                if unit.startswith("l"):
                    return f"${max(1, int(round(num * 1.2)))}K"
                return f"${max(1, int(round(num / 83.0))):,}"
            s = re.sub(r"(?:₹|Rs\.?\s*)\s*(\d[\d,]*(?:\.\d+)?)\s*(crores?|crs?|cr|lakhs?|lacs?|l)?\b", _inr_to_usd, s, flags=re.I)
            s = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s*(crores?|crs?)\b", lambda m: _fmt_usd(float(m.group(1).replace(",", "")) * 0.12), s, flags=re.I)
            s = s.replace("₹", "$")
        return s

    plan["meta_hi"] = _sanitize_meta_currency(plan["meta_hi"], "hi")
    plan["meta_en"] = _sanitize_meta_currency(plan["meta_en"], "en")
    plan["meta_hi"]["title"] = _pick_best_title(plan["meta_hi"], "hi")
    plan["meta_en"]["title"] = _pick_best_title(plan["meta_en"], "en")
    # Ensure Hindi titles don't carry trailing "| Manhwa" or "English Story" leaks
    plan["meta_hi"]["title"] = re.sub(r"\s*\|\s*manhwa.*$", "", plan["meta_hi"]["title"], flags=re.I).strip()
    print("Hindi Title:  ", plan["meta_hi"]["title"])
    print("English Title:", plan["meta_en"]["title"])

    char_tags = plan.get("character_tags") or {}
    all_scenes = []
    seq = 1
    prev_recap = "Opening of the story (start with a 15-second flash-forward cold open hook)."

    for ch in plan["chapters"]:
        print(f"Writing Chapter {ch['number']}: {ch['title_en']}...", flush=True)
        ch_prompt = f"""
Write Chapter {ch['number']} ({ch['title_en']}) of "{plan['meta_en']['title']}".
HINDI LOCALIZATION: company={plan.get('company_name_hi', 'Apex Group')}, names={json.dumps(plan.get('character_names_hi', {}))}, setting={plan.get('setting_hi', 'Mumbai')}
ENGLISH LOCALIZATION: company={plan.get('company_name_en', 'Sterling Holdings')}, names={json.dumps(plan.get('character_names_en', {}))}, setting={plan.get('setting_en', 'New York')}
CHARACTER OUTFIT LOCK TAGS (copy verbatim into booru_tags, zero proper names!): {json.dumps(char_tags)}
PREVIOUS CHAPTER RECAP (continue smoothly from here): {prev_recap}
CURRENT CHAPTER BEATS: {ch['beats']}

CRITICAL RULES:
1. For EVERY scene, write BOTH 'lines_hi' and 'lines_en' conveying the EXACT same story beat (1 to 2 short lines, ~28-35 words per scene).
2. In 'lines_hi', write ALL Hindi & English words in DEVANAGARI script for natural Hindi TTS. Use the HINDI LOCALIZATION names, Indian setting, and ₹ / crore / lakh currency.
3. In 'lines_en', write crisp, dramatic, natural English storytelling/dialogue. STRICTLY use ONLY the ENGLISH LOCALIZATION names, Western/global setting, and $ / million / billion USD. ZERO Indian names, rupees, lakhs, crores, or Hinglish words in 'lines_en'!
4. VOICE PACING & EMOTION: short punchy sentences, natural commas, and '...' ellipses right before twists.
5. 'speaker' must be one of: "narrator", "male_lead", "female", "villain", "father".
6. 'booru_tags' MUST be concise comma-separated anime/manhwa visual tags focusing on ONE solo character (copy their exact locked outfit/hair colors from CHARACTER OUTFIT LOCK TAGS verbatim!) + camera framing + expression + setting. NEVER put proper names or 2+ people in booru_tags!

SHOT-VARIETY DIRECTOR RULES (never repeat the same shot type twice in a row):
- wide establishing shot (environment, rain, mansion, city skyline)
- over-the-shoulder shot (dialogue tension)
- extreme close-up on eyes or clenched hand (emotional/impact spike)
- dramatic low-angle hero shot (MC aura/reveal)
- shocked reaction close-up (bystanders, villain, family)
- crisp side-profile silhouette (mystery/mood)

Return ONLY a JSON array of EXACTLY {cfg.scenes_per_chapter} scenes with keys:
- id
- lines_hi: [{{"speaker": "narrator|male_lead|female|villain|father", "text": "Devanagari Hinglish text for TTS", "text_hinglish": "Same line in clean Roman Hinglish for Shorts captions"}}]
- lines_en: [{{"speaker": "narrator|male_lead|female|villain|father", "text": "English text"}}]
- booru_tags: "comma-separated anime/manhwa visual tags"
- mood: "dramatic|emotional|luxury|tension"
- motion: "zoom_in|zoom_out|pan_left|pan_right|drift_up"
"""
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
            # Reinforce locked outfit/hair words verbatim to reduce Cloudflare drift without seeds
            lock_str = _detect_character_lock(raw_tags, char_tags)
            if lock_str:
                raw_low = raw_tags.lower()
                missing_parts = [
                    part.strip()
                    for part in lock_str.split(",")
                    if part.strip() and part.strip().lower() not in raw_low
                ]
                merged_tags = f"{', '.join(missing_parts)}, {raw_tags}" if missing_parts else raw_tags
            else:
                merged_tags = raw_tags
            s["booru_tags"] = raw_tags
            s["image_prompt"] = f"{merged_tags}, {STYLE_TAGS}"
            s["full_prompt"] = s["image_prompt"]
            all_scenes.append(s)
            seq += 1

        tail_lines = [l["text"] for sc in scenes[-2:] for l in sc.get("lines_en", [])]
        prev_recap = " ".join(tail_lines)[-400:]

    script_data = {
        "channel_name": cfg.channel_name,
        "meta_hi": plan["meta_hi"],
        "meta_en": plan["meta_en"],
        "character_tags": char_tags,
        "thumbnail_prompt": f"{plan['thumbnail_booru_tags']}, {STYLE_TAGS}",
        "scenes": all_scenes,
    }
    script_path.write_text(json.dumps(script_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Bilingual script complete: {len(all_scenes)} scenes generated!")
    return script_data
