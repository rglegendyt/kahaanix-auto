"""Shared configuration, environment helpers, and runtime episode state."""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

LANGUAGES = ["hi", "en"]
WIDTH, HEIGHT, FPS = 1920, 1080, 30
SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube"]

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
    "detailed modern luxury background, single continuous scene, 16:9 widescreen, "
    "clean background, blank signs, no signage, no neon signs, no text, no letters, "
    "no kanji, no chinese text, no korean text, no japanese text, no hangul, "
    "no watermark, no subtitles, no speech bubbles, no border, "
    "no split screen, no multiple panels, no comic panels, no collage"
)


def env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def get_secret(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def extract_json(text: str):
    """Parse JSON from raw Gemini output, tolerating markdown code fences."""
    import json

    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    raw = m.group(1).strip() if m else cleaned
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start_obj, start_arr = raw.find("{"), raw.find("[")
        if start_obj == -1 and start_arr == -1:
            raise
        if start_arr != -1 and (start_obj == -1 or start_arr < start_obj):
            end = raw.rfind("]")
            return json.loads(raw[start_arr : end + 1])
        end = raw.rfind("}")
        return json.loads(raw[start_obj : end + 1])


@dataclass
class EpisodeConfig:
    channel_name: str = field(default_factory=lambda: get_secret("CHANNEL_NAME", "KahaaniX"))
    history_file: Path = field(default_factory=lambda: Path.cwd() / "history.json")
    manual_slug: str = field(default_factory=lambda: get_secret("EPISODE_SLUG", ""))
    manual_idea: str = field(default_factory=lambda: get_secret("STORY_IDEA", ""))
    episode_slug: str = "ep_auto"
    story_idea: str = ""
    idea_source: str = ""
    idea_meta: dict = field(default_factory=dict)
    upload_privacy: str = field(default_factory=lambda: get_secret("UPLOAD_PRIVACY", "public"))
    target_minutes: int = field(default_factory=lambda: max(3, int(get_secret("TARGET_MINUTES", "15"))))

    image_provider: str = field(default_factory=lambda: get_secret("IMAGE_PROVIDER", "cloudflare").lower())
    cf_model: str = field(default_factory=lambda: get_secret("CF_MODEL", "@cf/black-forest-labs/flux-1-schnell"))
    img_width: int = field(default_factory=lambda: int(get_secret("IMG_WIDTH", "1024")))
    img_height: int = field(default_factory=lambda: int(get_secret("IMG_HEIGHT", "576")))
    img_steps: int = field(default_factory=lambda: int(get_secret("IMG_STEPS", "4")))
    enable_sharp_upsample: bool = field(default_factory=lambda: env_bool("ENABLE_SHARP_UPSAMPLE", True))

    bgm_provider: str = field(default_factory=lambda: get_secret("BGM_PROVIDER", "jamendo").lower())
    enable_ai_hook: bool = field(default_factory=lambda: env_bool("ENABLE_AI_HOOK", True))

    gemini_model: str = field(default_factory=lambda: get_secret("GEMINI_MODEL", "gemini-3.8-flash"))
    fallback_models: list[str] = field(default_factory=list)

    bgm_dir: Path = field(default_factory=lambda: Path.cwd() / "bgm_cache")
    work_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto")
    img_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto" / "images")
    audio_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto" / "audio")
    clip_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto" / "clips")
    hook_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto" / "ai_hook")
    fx_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto" / "fx_loops")
    card_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto" / "cards")
    out_dir: Path = field(default_factory=lambda: Path.cwd() / "episodes" / "ep_auto" / "output")

    chapters: int = 4
    scenes_per_chapter: int = 19

    def __post_init__(self) -> None:
        self.episode_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", self.manual_slug or self.episode_slug)
        total_scenes = max(8, int(round(self.target_minutes * 5.0)))
        self.chapters = (
            4 if self.target_minutes <= 15
            else (6 if self.target_minutes <= 25 else (8 if self.target_minutes <= 45 else 10))
        )
        self.scenes_per_chapter = max(2, round(total_scenes / self.chapters))
        if not self.fallback_models:
            fb_env = get_secret("GEMINI_FALLBACK_MODELS", "")
            self.fallback_models = (
                [m.strip() for m in fb_env.split(",") if m.strip()]
                if fb_env
                else ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
            )
        self.init_dirs()

    def init_dirs(self) -> None:
        self.work_dir = Path.cwd() / "episodes" / self.episode_slug
        self.img_dir = self.work_dir / "images"
        self.audio_dir = self.work_dir / "audio"
        self.clip_dir = self.work_dir / "clips"
        self.hook_dir = self.work_dir / "ai_hook"
        self.fx_dir = self.work_dir / "fx_loops"
        self.card_dir = self.work_dir / "cards"
        self.out_dir = self.work_dir / "output"
        for d in (
            self.img_dir, self.audio_dir, self.clip_dir, self.bgm_dir,
            self.hook_dir, self.fx_dir, self.card_dir, self.out_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        for lang in LANGUAGES:
            (self.audio_dir / lang).mkdir(parents=True, exist_ok=True)
            (self.clip_dir / lang).mkdir(parents=True, exist_ok=True)
