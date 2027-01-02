#!/usr/bin/env python3
"""KahaaniX Auto — thin orchestrator delegating to modular `kahaanix/` package."""
import asyncio

from kahaanix.audio_assets import prepare_audio_assets
from kahaanix.config import EpisodeConfig
from kahaanix.history import mark_episode_done, resolve_episode
from kahaanix.images import generate_all_images
from kahaanix.script_gen import generate_script
from kahaanix.tts import generate_all_tts
from kahaanix.uploader import upload_all_videos
from kahaanix.video import render_all_videos


def main() -> None:
    cfg = resolve_episode(EpisodeConfig())
    script_data = generate_script(cfg)
    audio_assets = prepare_audio_assets(cfg)
    generate_all_images(cfg, script_data)
    asyncio.run(generate_all_tts(cfg, script_data))
    render_all_videos(cfg, script_data, audio_assets)
    upload_all_videos(cfg)
    mark_episode_done(cfg)
    print("\nALL DONE! Output folder:", cfg.out_dir)


if __name__ == "__main__":
    main()
