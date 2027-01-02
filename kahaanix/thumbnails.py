"""High-CTR beveled HUD thumbnails (Playwright + Pillow fallback) and vertical Shorts thumbnails."""
import base64
import html
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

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


def load_font(sz: int):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def fit_font(draw, text: str, max_width: int, start_size: int, min_size: int = 36):
    sz = start_size
    while sz >= min_size:
        f = load_font(sz)
        bb = draw.textbbox((0, 0), text, font=f)
        if (bb[2] - bb[0]) <= max_width:
            return f
        sz -= 4
    return load_font(min_size)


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
        f = load_font(sz)
        if draw.textbbox((0, 0), text, font=f, stroke_width=stroke_w)[2] <= max_w:
            return f, sz
        sz -= 4
    return load_font(40), 40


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
    img_uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    t_esc = html.escape(top_text.strip())
    b_esc = html.escape(bot_text.strip())
    badge_html = f'<div class="ep-badge">{html.escape(badge_text.strip())}</div>' if badge_text.strip() else ""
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


def build_high_ctr_thumbnail(
    img_dir: Path,
    meta: dict,
    all_scenes: list[dict],
    out_jpg: Path,
    theme_override: str = "",
    hero_override: Path | None = None,
    top_override: str = "",
    bot_override: str = "",
) -> None:
    hero_path = Path(hero_override) if hero_override and Path(hero_override).exists() else (img_dir / "thumbnail_bg.png")
    if not hero_path.exists():
        mid_cand = img_dir / f"scene_{len(all_scenes)//2:03d}.png"
        hero_path = mid_cand if mid_cand.exists() else next(iter(sorted(img_dir.glob("*.png"))), hero_path)
    tc = meta["thumbnail"]
    top_t = (top_override or tc["top_text"]).upper().strip()
    bot_t = (bot_override or tc["bottom_text"]).upper().strip()
    theme_name = theme_override or pick_hud_theme(f"{meta.get('title', '')} {top_t} {bot_t}")

    if render_hud_thumbnail_playwright(hero_path, top_t, bot_t, Path(out_jpg), theme_name=theme_name, badge_text=""):
        print(f"[THUMB] Saved {out_jpg} [Playwright-HUD/{theme_name}] from {hero_path.name}", flush=True)
        return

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


def _wrap_thumb_lines(draw, text: str, max_width: int, max_size: int, stroke: int) -> tuple[list[str], ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    words = text.split()
    if not words:
        return [""], load_font(max_size)
    # Try single line first if short enough
    f1, _ = _fit_cover_font(draw, text, max_width, max_size, stroke)
    if len(words) <= 2 or getattr(f1, "size", 0) >= 62:
        return [text], f1
    # Otherwise split into 2 balanced lines for larger, unclipped readability
    best_split = (len(words) + 1) // 2
    best_diff = 999
    for i in range(1, len(words)):
        diff = abs(len(" ".join(words[:i])) - len(" ".join(words[i:])))
        if diff < best_diff:
            best_diff = diff
            best_split = i
    lines = [" ".join(words[:best_split]), " ".join(words[best_split:])]
    longest = max(lines, key=len)
    f2, _ = _fit_cover_font(draw, longest, max_width, max_size, stroke)
    return lines, f2


def build_short_thumbnail(img_dir: Path, meta: dict, out_jpg: Path, hero_override: Path | None = None, top_override: str = "", bot_override: str = "") -> None:
    hero_path = Path(hero_override) if hero_override and Path(hero_override).exists() else (img_dir / "thumbnail_bg.png")
    if not hero_path.exists():
        hero_path = img_dir / "scene_001.png"
    W, H = 1080, 1920
    src = Image.open(hero_path).convert("RGB")
    bg = ImageEnhance.Brightness(src.resize((W, H), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=24))).enhance(0.42)
    fg_h = int(W * src.height / src.width)
    fg = ImageEnhance.Sharpness(ImageEnhance.Color(ImageEnhance.Contrast(src.resize((W, fg_h), Image.Resampling.LANCZOS)).enhance(1.22)).enhance(1.26)).enhance(1.20)
    fg_y = (H - fg_h) // 2
    bg.paste(fg, (0, fg_y))
    canvas = bg.convert("RGBA")

    d = ImageDraw.Draw(canvas)
    d.rectangle([(0, fg_y - 10), (W, fg_y)], fill=(230, 30, 42, 255))
    d.rectangle([(0, fg_y - 14), (W, fg_y - 10)], fill=(255, 200, 61, 255))
    d.rectangle([(0, fg_y + fg_h), (W, fg_y + fg_h + 10)], fill=(230, 30, 42, 255))
    d.rectangle([(0, fg_y + fg_h + 10), (W, fg_y + fg_h + 14)], fill=(255, 200, 61, 255))

    sh = meta.get("shorts", {})
    top_t = (top_override or sh.get("thumb_top", meta["thumbnail"]["top_text"])).upper().strip()
    bot_t = (bot_override or sh.get("thumb_bottom", meta["thumbnail"]["bottom_text"])).upper().strip()
    top_lines, f_top = _wrap_thumb_lines(d, top_t, 940, 88, 9)
    bot_lines, f_bot = _wrap_thumb_lines(d, bot_t, 940, 96, 10)

    top_lh = int(getattr(f_top, "size", 72) * 1.15)
    top_block_h = len(top_lines) * top_lh
    ty = max(180, fg_y - top_block_h - 70)
    for ln in top_lines:
        w = d.textbbox((0, 0), ln, font=f_top, stroke_width=9)[2]
        _cover_text(d, (W - w) // 2, ty, ln, f_top, (255, 255, 255), 9)
        ty += top_lh

    bot_lh = int(getattr(f_bot, "size", 78) * 1.15)
    by = min(H - 340 - len(bot_lines) * bot_lh, fg_y + fg_h + 65)
    for ln in bot_lines:
        w = d.textbbox((0, 0), ln, font=f_bot, stroke_width=10)[2]
        _cover_text(d, (W - w) // 2, by, ln, f_bot, (255, 46, 58), 10)
        by += bot_lh

    d.rectangle([(0, 0), (W - 1, H - 1)], outline=(255, 200, 61, 255), width=8)
    canvas.convert("RGB").save(out_jpg, "JPEG", quality=95)
