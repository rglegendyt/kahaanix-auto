"""Structured story history with 10-episode job/prop cooldown to prevent repeat professions."""
import json
import random
import re
import time
from pathlib import Path

from .config import EpisodeConfig, extract_json, get_secret

JOB_COOLDOWN = 10
PROP_COOLDOWN = 10
TWIST_COOLDOWN = 4
SETTING_COOLDOWN = 4

# 20 distinct grounded protagonist professions (no repeat jobs inside 10 episodes!)
PROFESSION_POOL = [
    ("security_guard", "retired 60-year-old night security guard"),
    ("driver", "quiet personal chauffeur or veteran cab driver"),
    ("nurse", "humble hospital night-shift nurse or ward assistant"),
    ("teacher", "soft-spoken small-town school teacher"),
    ("tailor", "struggling master tailor at a tiny shop"),
    ("mechanic", "grease-stained garage mechanic"),
    ("librarian", "quiet archivist or rare-book librarian"),
    ("janitor", "night-shift corporate cleaner"),
    ("waiter", "part-time luxury banquet waiter"),
    ("farmer", "simple farmer's son visiting the big city"),
    ("accountant", "underpaid junior clerk or bookkeeper"),
    ("carpenter", "traditional woodworker or furniture craftsman"),
    ("watchmaker", "quiet antique watch repairman"),
    ("baker", "early-morning neighborhood baker"),
    ("florist", "small flower-stall owner"),
    ("cobbler", "roadside shoe repair artisan"),
    ("pharmacist", "humble small-clinic pharmacist"),
    ("electrician", "quiet building maintenance electrician"),
    ("boatman", "river ferry boatman or harbor worker"),
    ("cook", "fired roadside dhaba or diner cook"),
]

TWIST_POOL = [
    "secret_founder",
    "silent_investor",
    "sovereign_creditor",
    "hidden_heir",
    "patent_owner",
    "emergency_buyer",
    "board_proxy",
    "bank_trustee",
    "family_benefactor",
    "landlord_owner",
]

SETTING_POOL = [
    "corporate_hq",
    "luxury_hotel",
    "hospital_chain",
    "wedding_stage",
    "auction_hall",
    "private_airport",
    "seaport_ministry",
    "bank_vault",
    "university_gala",
    "heritage_estate",
    "fine_dining_kitchen",
    "railway_terminal",
]

JOB_DETECTORS: dict[str, re.Pattern[str]] = {
    "security_guard": re.compile(r"\b(security guard|watchman|gatekeeper)\b", re.I),
    "driver": re.compile(r"\b(driver|chauffeur|cab|taxi|delivery rider|rider)\b", re.I),
    "nurse": re.compile(r"\b(nurse|ward assistant|orderly|caregiver)\b", re.I),
    "teacher": re.compile(r"\b(teacher|professor|tutor|principal)\b", re.I),
    "tailor": re.compile(r"\b(tailor|seamstress|boutique worker)\b", re.I),
    "mechanic": re.compile(r"\b(mechanic|garage worker|auto repair)\b", re.I),
    "librarian": re.compile(r"\b(librarian|archivist|bookkeeper)\b", re.I),
    "janitor": re.compile(r"\b(janitor|cleaner|sweeper|housekeeping)\b", re.I),
    "waiter": re.compile(r"\b(waiter|server|bartender|busboy)\b", re.I),
    "farmer": re.compile(r"\b(farmer|villager|orchard)\b", re.I),
    "accountant": re.compile(r"\b(accountant|junior clerk|auditor|cashier)\b", re.I),
    "carpenter": re.compile(r"\b(carpenter|woodworker|furniture maker)\b", re.I),
    "watchmaker": re.compile(r"\b(watchmaker|watch repairman|watch repair|clockmaker|pocket watch|antique watch|timepiece)\b", re.I),
    "baker": re.compile(r"\b(baker|bakery|pastry)\b", re.I),
    "florist": re.compile(r"\b(florist|flower[- ]stall|flower seller)\b", re.I),
    "cobbler": re.compile(r"\b(cobbler|shoe repair|shoemaker)\b", re.I),
    "pharmacist": re.compile(r"\b(pharmacist|chemist shop|apothecary)\b", re.I),
    "electrician": re.compile(r"\b(electrician|lineman|wiring technician)\b", re.I),
    "boatman": re.compile(r"\b(boatman|ferryman|fisherman|harbor worker)\b", re.I),
    "cook": re.compile(r"\b(dhaba|cook|chef|street food|kitchen worker)\b", re.I),
    "intern": re.compile(r"\b(intern|trainee)\b", re.I),
    "daughter_in_law": re.compile(r"\b(daughter-in-law|bahu|bride)\b", re.I),
}

PROP_DETECTORS: dict[str, re.Pattern[str]] = {
    "watch": re.compile(r"\b(pocket watch|timepiece|wrist[- ]?watch|antique watch|vintage watch|broken watch|gold watch|silver watch|heirloom watch|clock)\b", re.I),
    "phone_call": re.compile(r"\b(phone call|locked number|one call|sim card)\b", re.I),
    "bungalow_deed": re.compile(r"\b(bungalow|ancestral house|deed|land charter)\b", re.I),
    "hospital_record": re.compile(r"\b(hospital|medical bill|surgery|sick mother)\b", re.I),
    "wedding_ring": re.compile(r"\b(wedding|bride|groom|ring|convoy)\b", re.I),
    "recipe_knife": re.compile(r"\b(dhaba|recipe|stove|ladle|dish)\b", re.I),
    "hotel_key": re.compile(r"\b(luxury hotel|five-star hotel|hotel key|banquet)\b", re.I),
    "blueprint": re.compile(r"\b(blueprint|patent|prototype|ledger)\b", re.I),
}

_IDEA_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "their", "then",
    "next", "day", "who", "his", "her", "him", "she", "they", "them", "was", "are",
    "out", "own", "owns", "owner", "secret", "secretly", "returns", "turns", "later",
    "years", "humiliated", "mocked", "fired", "poor", "rich", "family", "billionaire",
    "company", "chain", "unaware", "everyone", "after", "when", "until", "becomes",
}


def infer_tags(idea_text: str) -> dict[str, str]:
    """Infer structured job/prop/twist/setting tags from a plain-text story idea."""
    low = (idea_text or "").lower()
    job = next((k for k, pat in JOB_DETECTORS.items() if pat.search(low)), "")
    prop = next((k for k, pat in PROP_DETECTORS.items() if pat.search(low)), "")

    if "sovereign creditor" in low or "creditor" in low:
        twist = "sovereign_creditor"
    elif "founder" in low:
        twist = "secret_founder"
    elif "investor" in low:
        twist = "silent_investor"
    elif "buys back" in low or "auction" in low:
        twist = "emergency_buyer"
    elif "heir" in low:
        twist = "hidden_heir"
    elif "freezes" in low:
        twist = "board_proxy"
    else:
        twist = "secret_owner" if "owner" in low or "owns" in low else ""

    if "seaport" in low or "ministry" in low:
        setting = "seaport_ministry"
    elif "hospital" in low:
        setting = "hospital_chain"
    elif "wedding" in low:
        setting = "wedding_stage"
    elif "hotel" in low or "gala" in low:
        setting = "luxury_hotel"
    elif "bungalow" in low or "auction" in low:
        setting = "auction_hall"
    elif "boardroom" in low or "company" in low:
        setting = "corporate_hq"
    else:
        setting = ""

    return {"job": job, "prop": prop, "twist": twist, "setting": setting}


def load_history(history_file: Path) -> dict:
    """Backward-compatible loader supporting both legacy used_ideas and structured entries."""
    base = {"last_episode": 5, "used_ideas": [], "entries": []}
    if not history_file.exists():
        return base
    try:
        data = json.loads(history_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return base
        data.setdefault("last_episode", 5)
        used = [str(x).strip() for x in (data.get("used_ideas") or []) if str(x).strip()]
        entries = list(data.get("entries") or [])
        known_ideas = {str(e.get("idea") or "").strip() for e in entries if isinstance(e, dict)}
        for idx, idea_txt in enumerate(used, 1):
            if idea_txt not in known_ideas:
                tags = infer_tags(idea_txt)
                entries.append({"episode": f"legacy_{idx:02d}", "idea": idea_txt, **tags})
        data["used_ideas"] = used
        data["entries"] = entries
        return data
    except Exception:
        return base


def idea_jaccard(a: str, b: str) -> float:
    ta = {w for w in re.findall(r"[a-z]+", a.lower()) if len(w) >= 4 and w not in _IDEA_STOPWORDS}
    tb = {w for w in re.findall(r"[a-z]+", b.lower()) if len(w) >= 4 and w not in _IDEA_STOPWORDS}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def get_cooldown_sets(history: dict) -> dict[str, set[str]]:
    entries = history.get("entries") or []
    return {
        "jobs": {e.get("job", "") for e in entries[-JOB_COOLDOWN:] if e.get("job")},
        "props": {e.get("prop", "") for e in entries[-PROP_COOLDOWN:] if e.get("prop")},
        "twists": {e.get("twist", "") for e in entries[-TWIST_COOLDOWN:] if e.get("twist")},
        "settings": {e.get("setting", "") for e in entries[-SETTING_COOLDOWN:] if e.get("setting")},
    }


def pick_fresh_trope(history: dict, rng: random.Random | None = None) -> tuple[str, str, str, str]:
    r = rng or random.SystemRandom()
    cd = get_cooldown_sets(history)
    jobs = [(k, d) for k, d in PROFESSION_POOL if k not in cd["jobs"]] or PROFESSION_POOL
    job_key, job_desc = r.choice(jobs)
    twists = [t for t in TWIST_POOL if t not in cd["twists"]] or TWIST_POOL
    settings = [s for s in SETTING_POOL if s not in cd["settings"]] or SETTING_POOL
    return job_key, job_desc, r.choice(twists), r.choice(settings)


def detect_history_collision(cand_idea: str, history: dict, cand_meta: dict | None = None) -> str | None:
    """Block repeated professions/props (last 10 episodes) or near-duplicate plots."""
    cd = get_cooldown_sets(history)
    inferred = infer_tags(cand_idea)
    cand_job = str((cand_meta or {}).get("job") or "").strip().lower() or inferred["job"]
    cand_prop = str((cand_meta or {}).get("prop") or "").strip().lower() or inferred["prop"]

    if cand_job and cand_job in cd["jobs"]:
        return f"Repeated profession '{cand_job}' (used within last {JOB_COOLDOWN} episodes)."
    for jkey in cd["jobs"]:
        pat = JOB_DETECTORS.get(jkey)
        if pat and pat.search(cand_idea):
            return f"Profession text matched cooled-down job '{jkey}'."

    if cand_prop and cand_prop in cd["props"]:
        return f"Repeated prop '{cand_prop}' (used within last {PROP_COOLDOWN} episodes)."
    for pkey in cd["props"]:
        pat = PROP_DETECTORS.get(pkey)
        if pat and pat.search(cand_idea):
            return f"Prop text matched cooled-down prop '{pkey}'."

    used_ideas = history.get("used_ideas") or []
    max_sim = max((idea_jaccard(cand_idea, u) for u in used_ideas[-25:]), default=0.0)
    if max_sim >= 0.32:
        return f"Plot too similar to a past episode (Jaccard={max_sim:.2f})."
    return None


def auto_generate_idea(cfg: EpisodeConfig, history: dict) -> tuple[str, str, dict]:
    from google import genai
    from google.genai import types

    api_keys = [(k, get_secret(k)) for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2") if get_secret(k)]
    assert api_keys, "GEMINI_API_KEY secret is required to auto-generate a new story idea!"
    next_num = int(history.get("last_episode", 5)) + 1
    used_ideas = history.get("used_ideas") or []
    cd = get_cooldown_sets(history)
    job_key, job_desc, twist_key, setting_key = pick_fresh_trope(history)
    used_list = "\n".join(f"- {x}" for x in used_ideas[-20:]) or "- (none)"
    blocked_jobs_txt = ", ".join(sorted(cd["jobs"])) or "(none)"
    blocked_props_txt = ", ".join(sorted(cd["props"])) or "(none)"
    extra_warn = ""

    def _build_prompt(warn: str) -> str:
        return f"""
You are a viral YouTube storytelling strategist for KahaaniX (emotional Indian/global drama, hidden identity, comeback, instant karma).
Invent ONE brand-new, ultra-gripping story idea using this formula:
[Underestimated Role] + [Public Humiliation / Betrayal] + [Time Jump or Next Day] + [Secret High-Status Reveal + Karma]

MANDATORY FRESH TROPE FOR THIS EPISODE:
- Profession (`job`): `{job_key}` ({job_desc})
- Reveal twist (`twist`): `{twist_key}`
- Setting (`setting`): `{setting_key}`

STRICT COOLDOWN — NEVER REUSE THESE (used in last {JOB_COOLDOWN} episodes):
- Blocked professions: {blocked_jobs_txt}
- Blocked signature props: {blocked_props_txt}
{warn}
Do NOT repeat or closely resemble any of these already-used ideas:
{used_list}

Return ONLY valid JSON:
{{
  "slug_suffix": "two_or_three_short_lowercase_words_with_underscores",
  "job": "{job_key}",
  "prop": "one_short_unique_object_key_lowercase",
  "twist": "{twist_key}",
  "setting": "{setting_key}",
  "idea": "One crisp, punchy sentence describing the full hook, humiliation, twist, and karma reveal."
}}
"""

    last_err = None
    models_to_try = [cfg.gemini_model] + [m for m in cfg.fallback_models if m != cfg.gemini_model]
    dead_models: set[str] = set()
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
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.92),
                    )
                    model_503_hits[model_name] = 0
                    data = extract_json(r.text)
                    cand_idea = str(data["idea"]).strip()
                    inferred = infer_tags(cand_idea)
                    meta = {
                        "job": str(data.get("job") or job_key).strip().lower() or job_key,
                        "prop": str(data.get("prop") or inferred["prop"] or "custom_item").strip().lower(),
                        "twist": str(data.get("twist") or twist_key).strip().lower() or twist_key,
                        "setting": str(data.get("setting") or setting_key).strip().lower() or setting_key,
                    }
                    collision = detect_history_collision(cand_idea, history, meta)
                    if collision and dup_retries < 3:
                        dup_retries += 1
                        print(f"  [Auto-Idea] Cooldown hit ({collision}), retrying ({dup_retries}/3)...", flush=True)
                        extra_warn = f"CORRECTION FROM LAST DRAFT: {collision} Pick a completely fresh profession, prop, and betrayal!\n"
                        continue
                    suffix = re.sub(r"[^a-z0-9_]", "_", str(data.get("slug_suffix", "")).strip().lower()).strip("_")[:24] or job_key
                    return f"ep{next_num:02d}_{suffix}", cand_idea, meta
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
            wait = min(40, 8 * (2 ** (round_idx - 1))) + random.uniform(0, 5)
            print(f"  [Auto-Idea] All live Gemini models busy (round {round_idx}/{max_rounds}) — waiting {wait:.1f}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Auto idea generation failed: {last_err}")


def resolve_episode(cfg: EpisodeConfig) -> EpisodeConfig:
    history = load_history(cfg.history_file)
    if cfg.manual_idea:
        cfg.idea_source = "manual"
        cfg.episode_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", cfg.manual_slug or f"ep{int(history['last_episode'])+1:02d}_custom")
        cfg.story_idea = cfg.manual_idea
        cfg.idea_meta = infer_tags(cfg.manual_idea)
        print(f"[IDEA] Using manual override -> {cfg.episode_slug}")
    else:
        cfg.idea_source = "auto"
        cfg.episode_slug, cfg.story_idea, cfg.idea_meta = auto_generate_idea(cfg, history)
        print(f"[IDEA] Gemini auto-generated -> {cfg.episode_slug} (tags={cfg.idea_meta})")

    cfg.init_dirs()
    print(f"=== {cfg.channel_name} | {cfg.episode_slug} | source={cfg.idea_source} ===")
    print(f"Idea: {cfg.story_idea}")
    print(f"Target: ~{cfg.target_minutes} min -> {cfg.chapters} chapters x {cfg.scenes_per_chapter} scenes = {cfg.chapters * cfg.scenes_per_chapter} scenes (+1 thumbnail)")
    print(f"Providers: image={cfg.image_provider}, bgm={cfg.bgm_provider}, ai_hook={cfg.enable_ai_hook}, privacy={cfg.upload_privacy}")
    return cfg


def mark_episode_done(cfg: EpisodeConfig) -> None:
    history = load_history(cfg.history_file)
    m = re.match(r"ep(\d+)", cfg.episode_slug)
    if m:
        history["last_episode"] = max(int(history.get("last_episode", 5)), int(m.group(1)))
    else:
        history["last_episode"] = int(history.get("last_episode", 5)) + 1

    if cfg.story_idea and cfg.story_idea not in history["used_ideas"]:
        history["used_ideas"].append(cfg.story_idea)

    inferred = infer_tags(cfg.story_idea)
    entry = {
        "episode": cfg.episode_slug,
        "idea": cfg.story_idea,
        "job": cfg.idea_meta.get("job") or inferred["job"],
        "prop": cfg.idea_meta.get("prop") or inferred["prop"],
        "twist": cfg.idea_meta.get("twist") or inferred["twist"],
        "setting": cfg.idea_meta.get("setting") or inferred["setting"],
    }
    entries = list(history.get("entries") or [])
    if not any(e.get("idea") == cfg.story_idea for e in entries if isinstance(e, dict)):
        entries.append(entry)
    history["entries"] = entries[-40:]
    history["used_ideas"] = history["used_ideas"][-40:]
    cfg.history_file.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[HISTORY] Saved {cfg.episode_slug} (last_episode={history['last_episode']}, job={entry['job']}, prop={entry['prop']}, total={len(history['entries'])})")
