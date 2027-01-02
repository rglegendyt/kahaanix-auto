"""Image generation via Cloudflare Workers AI (+ optional HF ZeroGPU fallback & gentle sharpness polish).

Honest limit note:
  Cloudflare's free `flux-1-schnell` returns 1024x576 frames (below 1080p) and rejects `seed`
  (HTTP 400 code 5006). We apply crisp Lanczos + subtle sharpness enhancement and repeat locked
  outfit/hair tags in every prompt, though software sharpening cannot invent missing source detail.
"""
import base64
import io
import re
import shutil
import time
from pathlib import Path

import requests
from PIL import Image, ImageEnhance

from .config import EpisodeConfig, get_secret

_HF_IMG_CLIENT = None
_CF_ACCTS: list[tuple[str, str, str]] = []
_CF_DEAD_ACCTS: set[str] = set()


def _get_cf_accounts() -> list[tuple[str, str, str]]:
    global _CF_ACCTS
    if not _CF_ACCTS:
        for suf in ("", "_2"):
            a = get_secret(f"CF_ACCOUNT_ID{suf}")
            t = get_secret(f"CF_API_TOKEN{suf}")
            if a and t:
                _CF_ACCTS.append((f"CF{suf or '_1'}", a, t))
    return [acc for acc in _CF_ACCTS if acc[0] not in _CF_DEAD_ACCTS]


def _role_seed(prompt: str, idx: int = 0) -> int:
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


def sanitize_cf_nsfw_prompt(prompt: str) -> str:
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


def polish_sharpness(im: Image.Image) -> Image.Image:
    """Gentle pre-upscale crispness polish (avoids harsh halos or over-sharpened artifacts)."""
    im = ImageEnhance.Contrast(im).enhance(1.04)
    im = ImageEnhance.Color(im).enhance(1.05)
    im = ImageEnhance.Sharpness(im).enhance(1.12)
    return im


def _strip_flux_neg_triggers(prompt: str) -> str:
    """Flux Schnell has no negative_prompt field; words like 'no neon signs' or 'no kanji' trigger them."""
    pat = r"\b(?:no|without|zero)\s+(?:neon\s+signs?|signage|signs?|text|letters?|kanji|chinese(?:\s+text)?|korean(?:\s+text)?|japanese(?:\s+text)?|hangul|subtitles?|speech\s+bubbles?|watermarks?|logos?)\b|\bblank\s+signs?\b"
    cleaned = re.sub(pat, " ", prompt, flags=re.IGNORECASE)
    return re.sub(r"\s*,\s*,+", ", ", re.sub(r"\s+", " ", cleaned)).strip(" ,")


def _gen_image_cloudflare(cfg: EpisodeConfig, prompt: str, out_png: Path, retries: int = 4) -> None:
    if not _get_cf_accounts():
        raise RuntimeError("CF_ACCOUNT_ID/CF_API_TOKEN secrets are required (or all CF accounts exhausted)!")

    raw_clean = _strip_flux_neg_triggers(" ".join(re.sub(r"[\[\]{}]", " ", prompt).split()))
    clean_prompt = sanitize_cf_nsfw_prompt(raw_clean)[:1500]
    payload_candidates = [
        {"prompt": clean_prompt, "steps": cfg.img_steps},
        {"prompt": clean_prompt},
    ]

    last_err = None
    for attempt in range(1, retries + 1):
        live_accts = _get_cf_accounts()
        if not live_accts:
            break
        for label, acct, token in list(live_accts):
            url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{cfg.cf_model}"
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
            try:
                r = None
                for pi, payload in enumerate(payload_candidates):
                    r = requests.post(url, headers=headers, json=payload, timeout=90)
                    if r.status_code == 400:
                        print(f"    [{label} 400 payload#{pi+1}]: {r.text[:350]}", flush=True)
                        if "8007" in r.text or "nsfw" in r.text.lower():
                            clean_prompt = sanitize_cf_nsfw_prompt(clean_prompt)
                            for p_cand in payload_candidates:
                                p_cand["prompt"] = clean_prompt
                            print(f"    [{label}] Sanitized prompt after 8007 NSFW false-positive — retrying cleanly.", flush=True)
                            r = requests.post(url, headers=headers, json={"prompt": clean_prompt, "steps": cfg.img_steps}, timeout=90)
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

                im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                if cfg.enable_sharp_upsample:
                    im = polish_sharpness(im)
                im.save(out_png, format="PNG")
                return
            except Exception as e:
                last_err = e
        if attempt < retries and _get_cf_accounts():
            time.sleep(2 * attempt)
    raise RuntimeError(f"Cloudflare image failed after {retries} retries: {last_err}")


def _gen_image_hf_space(cfg: EpisodeConfig, prompt: str, out_png: Path, space_id: str = "cagliostrolab/animagine-xl-3.1", seed: int = 0) -> None:
    global _HF_IMG_CLIENT
    from gradio_client import Client

    hf_token = get_secret("HF_TOKEN")
    if _HF_IMG_CLIENT is None:
        _HF_IMG_CLIENT = Client(space_id, token=hf_token or None, httpx_kwargs={"timeout": 180})
    res = _HF_IMG_CLIENT.predict(
        prompt[:1500],
        "lowres, bad anatomy, bad hands, text, watermark, signature, blurry, speech bubble, split screen, multiple panels, extra limbs, distorted face",
        int(seed or 0),
        int(cfg.img_width),
        int(cfg.img_height),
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


def generate_image(cfg: EpisodeConfig, prompt: str, out_png: Path, seed: int = 0) -> None:
    if cfg.image_provider == "hf_space":
        return _gen_image_hf_space(cfg, prompt, out_png, seed=seed)
    try:
        return _gen_image_cloudflare(cfg, prompt, out_png)
    except Exception as cf_err:
        if get_secret("HF_TOKEN"):
            print(f"    [CF error -> HF ZeroGPU fallback]: {cf_err}", flush=True)
            return _gen_image_hf_space(cfg, prompt, out_png, seed=seed)
        raise


def generate_all_images(cfg: EpisodeConfig, script_data: dict) -> None:
    from .image_qa import check_image_quality, pick_best_clean_image

    all_scenes = script_data["scenes"]
    if cfg.image_provider == "cloudflare":
        print(
            f"[CLOUDFLARE] Note: {cfg.cf_model} outputs {cfg.img_width}x{cfg.img_height} (below 1080p) "
            f"and rejects HTTP seed (5006); applying outfit-tag locks, anti-CJK prompts, QA gate & sharp_upsample={cfg.enable_sharp_upsample}.",
            flush=True,
        )
    t0 = time.time()
    generated = 0
    for idx, s in enumerate(all_scenes, 1):
        out_img = cfg.img_dir / f"{s['id']}.png"
        if out_img.exists() and out_img.stat().st_size > 10_000:
            continue
        prompt = s.get("full_prompt") or s.get("image_prompt") or s.get("booru_tags", "")
        seed = _role_seed(prompt, idx)
        generate_image(cfg, prompt, out_img, seed=seed)
        qa = check_image_quality(out_img)
        if not qa["ok"]:
            print(f"  [QA RETRY] {out_img.name} failed ({qa['issues']}) — regenerating once...", flush=True)
            retry_prompt = f"single full-bleed cinematic frame, clean blank background, zero text, zero panels, {prompt}"
            try:
                cand_tmp = out_img.with_suffix(".retry.png")
                generate_image(cfg, retry_prompt, cand_tmp, seed=seed + 17)
                qa2 = check_image_quality(cand_tmp)
                if qa2["ok"] or qa2["score"] > qa["score"]:
                    shutil.move(str(cand_tmp), str(out_img))
                    print(f"  [QA RETRY] {out_img.name} improved ({qa['score']:.1f} -> {qa2['score']:.1f}, issues={qa2['issues']}).", flush=True)
                else:
                    cand_tmp.unlink(missing_ok=True)
            except Exception as qe:
                print(f"  [QA RETRY] skipped ({qe})", flush=True)
        generated += 1
        if generated % 5 == 0 or idx == len(all_scenes):
            elapsed = time.time() - t0
            eta_min = ((elapsed / max(1, generated)) * (len(all_scenes) - idx)) / 60
            print(f"[{cfg.image_provider.upper()}] {idx}/{len(all_scenes)} ready | new={generated} | ETA {eta_min:.1f}m", flush=True)

    thumb_img = cfg.img_dir / "thumbnail_bg.png"
    if not thumb_img.exists() or thumb_img.stat().st_size < 10_000:
        print("Generating hero thumbnail_bg.png...", flush=True)
        try:
            generate_image(cfg, script_data["thumbnail_prompt"], thumb_img, seed=20269999)
        except Exception as tb_err:
            print(f"[THUMB] thumbnail_bg generation skipped ({tb_err}) — reusing cleanest scene image.", flush=True)
        if thumb_img.exists():
            tqa = check_image_quality(thumb_img)
            if not tqa["ok"]:
                print(f"[THUMB-QA] thumbnail_bg.png failed ({tqa['issues']}) — picking cleanest scene frame!", flush=True)
                best_p, best_r = pick_best_clean_image(sorted(cfg.img_dir.glob("scene_*.png")))
                if best_p and best_r and (best_r["ok"] or best_r["score"] > tqa["score"]):
                    shutil.copy2(best_p, thumb_img)
                    print(f"[THUMB-QA] Replaced thumbnail_bg.png with {best_p.name} (score={best_r['score']:.1f}).", flush=True)
        else:
            best_p, _ = pick_best_clean_image(sorted(cfg.img_dir.glob("scene_*.png")))
            if best_p:
                shutil.copy2(best_p, thumb_img)

    # Optional remote LTX-Video cold-open hook (first 2 scenes via live HF ZeroGPU Spaces)
    hf_token = get_secret("HF_TOKEN")
    if cfg.enable_ai_hook and hf_token:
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
                src_png = cfg.img_dir / f"{sid}.png"
                out_hook = cfg.hook_dir / f"{sid}.mp4"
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
