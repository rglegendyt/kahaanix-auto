# KahaaniX Auto (No-GPU Episode Builder)

A simple, **no-GPU** automated YouTube pipeline that runs on **GitHub Actions + Cloudflare Workers AI (free tier)**. It writes a bilingual story (**Hindi + English**), generates images, records voiceovers, edits full 1080p videos + Shorts + thumbnails, and uploads to YouTube automatically.

---

## Project Layout (Split into Small Easy Files)

| File | What it does |
|---|---|
| `run_episode.py` | Thin main starter — runs the 7 pipeline steps in order |
| `kahaanix/config.py` | Settings from environment variables & episode folder setup |
| `kahaanix/history.py` | Story idea generator + **10-episode profession & prop cooldown** (prevents repeating stories like two watchmakers in a row) |
| `kahaanix/script_gen.py` | Writes bilingual Hindi/English script, CTR titles, and locked character outfit tags using Gemini |
| `kahaanix/audio_assets.py` | Downloads copyright-free Jamendo BGM (or generates ambient pads) + SFX + rain/room ambience |
| `kahaanix/images.py` | Generates images via Cloudflare Workers AI (+ optional HF ZeroGPU fallback), adds character outfit lock & gentle sharpening |
| `kahaanix/tts.py` | Multi-voice narration via Kokoro-82M (CPU) with `edge-tts` fallback |
| `kahaanix/thumbnails.py` | Playwright beveled HUD thumbnails (+ Pillow fallback) & vertical Shorts thumbnails |
| `kahaanix/video.py` | Renders 1080p30 videos (Lanczos upscale + gentle `unsharp` + rain/embers FX + ducked BGM + `.srt` + 2 Shorts) |
| `kahaanix/uploader.py` | Uploads videos, Shorts, playlists, captions & registers A/B tests |
| `ab_tester.py` | Evaluates active YouTube A/B tests |
| `backup_drive.py` / `rescue_drive.py` | Google Drive failure backups |
| `notify.py` | Discord / Telegram run status notifications |

---

## GitHub Actions Secrets (Settings → Secrets and variables → Actions)

**Required:**
- `GEMINI_API_KEY` — writes the story idea and bilingual script
- `CF_ACCOUNT_ID` & `CF_API_TOKEN` — Cloudflare Workers AI free-tier image generation

**Optional (recommended):**
- `GEMINI_API_KEY_2` — backup Gemini key if the first hits rate limits
- `CF_ACCOUNT_ID_2` & `CF_API_TOKEN_2` — second free Cloudflare account for extra daily image quota
- `YT_TOKEN_HI` & `YT_TOKEN_EN` — YouTube OAuth tokens for auto-upload (skips upload safely if omitted)
- `JAMENDO_CLIENT_ID` — real mood BGM (uses built-in ambient pads if missing)
- `HF_TOKEN` — enables optional Hugging Face ZeroGPU LTX-Video cold-open hook & image fallback
- `GDRIVE_TOKEN` — backs up rendered videos to Google Drive if a run fails
- `DISCORD_WEBHOOK_URL` / `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` — status alerts

## Useful Repo Variables (Optional)

- `TARGET_MINUTES` (default: `15`) — video length
- `IMAGE_PROVIDER` (`cloudflare` or `hf_space`)
- `BGM_PROVIDER` (`jamendo` or `ambient`)
- `ENABLE_SHARP_UPSAMPLE` (`true`/`false`, default: `true`) — applies gentle Lanczos + sharpening when enlarging Cloudflare `1024×576` frames to `1920×1080`
- `UPLOAD_PRIVACY` (`public`, `unlisted`, or `private`)

## How to Run Manually

1. Open GitHub → **Actions** → **KahaaniX Episode Builder (No-GPU)**
2. Click **Run workflow**
3. Leave `story_idea` blank to auto-generate a fresh idea (guaranteed not to repeat any profession or prop from the last 10 episodes in `history.json`), or type your own idea
4. Pick `privacy` (`private` or `unlisted` is great for tests!) and click **Run workflow**

## Honest Limits of the Free No-GPU Setup

- **Image resolution:** Cloudflare `flux-1-schnell` outputs `1024×576` images, which are smaller than full HD (`1920×1080`). We apply careful Lanczos upscaling and a subtle sharpening filter (`unsharp`) so lines look noticeably cleaner, **but software sharpening cannot create real detail that isn't in the original image.**
- **Character consistency:** Cloudflare `flux-1-schnell` rejects fixed `seed` numbers (`HTTP 400 code 5006`). To keep characters recognizable without seeds or IP-Adapter, the pipeline repeats locked clothing/hair/color tags verbatim in every scene — still, faces may shift slightly between shots.
- **Hindi voice warmth:** CPU Kokoro-82M / `edge-tts` works with zero GPU, but sounds less dramatic than Kaggle GPU `Indic Parler-TTS` (`Rohit`) used in `manhwa-noir-auto` and `manhwa-automator`.
- **Daily free quota:** Cloudflare's free tier is capped (~10,000 neurons/day). Adding `CF_ACCOUNT_ID_2` / `CF_API_TOKEN_2` doubles headroom for longer episodes.
- **Always disclose AI content** when publishing on YouTube.
