"""YouTube auto-upload (main videos, 2 scheduled Shorts/lang, playlists, captions, A/B enrollment)."""
import json
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from .config import EpisodeConfig, get_secret
from .video import yt_quoted_len

_KX_POWER_WORDS = {
    "billionaire", "secret", "revenge", "betrayed", "fired", "intern", "ceo",
    "owner", "shocked", "karma", "millionaire", "hidden", "truth", "exposed",
    "bought", "company", "boss", "manager", "rich", "poor", "twist", "dead",
}


def _parse_meta(meta_path: Path, is_short: bool = False) -> dict:
    raw = meta_path.read_text(encoding="utf-8")

    def sec(name: str) -> str:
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
        if yt_quoted_len(tags + [t]) > 490:
            break
        tags.append(t)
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


def _upload_video(yt, privacy: str, mp4: Path, thumb: Path, meta: dict, lang: str, publish_at_iso: str = "") -> str:
    status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}
    if publish_at_iso and privacy == "public":
        status["privacyStatus"] = "private"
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
    short_hooks = [(" | Full Story", "story"), (" | Karma!", "karma"), (" (Twist!)", "twist")] if lang == "en" else [(" | Full Story", "story"), (" | Karma!", "karma"), (" | Asli Sach!", "sach")]
    for suffix, kw in short_hooks:
        if kw not in low and len(clean) + len(suffix) <= 70:
            cands.append(f"{clean}{suffix}")
            break
    if len(cands) == 1 and not clean.endswith("!") and not clean.endswith("?") and len(clean) <= 69:
        cands.append(f"{clean}!")
    scored = [{"text": c, "score": _score_kx_title(c)} for c in cands]
    return scored[0]["text"], scored


def _ensure_playlist(yt, title: str, description: str = "") -> str | None:
    resp = yt.playlists().list(part="snippet", mine=True, maxResults=50).execute()
    for item in resp.get("items", []):
        if item.get("snippet", {}).get("title", "").strip().lower() == title.strip().lower():
            return item["id"]
    created = yt.playlists().insert(
        part="snippet,status",
        body={"snippet": {"title": title[:150], "description": description[:5000]}, "status": {"privacyStatus": "public"}},
    ).execute()
    return created.get("id")


def _add_to_playlist(yt, playlist_id: str, video_id: str) -> None:
    try:
        existing = yt.playlistItems().list(part="contentDetails", playlistId=playlist_id, videoId=video_id, maxResults=1).execute()
    except Exception:
        existing = {}
    if existing.get("items"):
        print(f"  Already in playlist ({playlist_id}), skipping duplicate insert.", flush=True)
        return
    try:
        yt.playlistItems().insert(
            part="snippet",
            body={"snippet": {"playlistId": playlist_id, "resourceId": {"kind": "youtube#video", "videoId": video_id}}},
        ).execute()
    except Exception as e:
        if "409" in str(e) or "already exists" in str(e).lower():
            print(f"  Already in playlist ({playlist_id}) [409], ok.", flush=True)
            return
        raise


def _upload_captions(yt, video_id: str, srt_path: Path, lang: str) -> None:
    if not srt_path.exists():
        return
    try:
        cap_name = "Hinglish" if lang == "hi" else "English"
        body = {"snippet": {"videoId": video_id, "language": lang, "name": cap_name, "isDraft": False}}
        yt.captions().insert(
            part="snippet", body=body,
            media_body=MediaFileUpload(str(srt_path), mimetype="application/octet-stream", resumable=False),
        ).execute()
        print(f"  Captions uploaded: {srt_path.name} ({cap_name})", flush=True)
    except Exception as e:
        print(f"  (Captions skipped: {e})", flush=True)


def upload_all_videos(cfg: EpisodeConfig) -> None:
    links_log: list[str] = []
    ab_summary: dict = {}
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
            (False, "Main", f"{cfg.episode_slug}_{lang}.mp4", f"youtube_meta_{lang}.txt", f"thumbnail_{lang}.jpg", ""),
            (True, "Best Short", f"{cfg.episode_slug}_{lang}_short.mp4", f"youtube_shorts_meta_{lang}.txt", f"thumbnail_{lang}_short.jpg", (now_utc + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")),
        )
        for is_short, role_label, mp4_name, meta_name, thumb_name, pub_iso in upload_plan:
            mp4, meta_p, thumb = cfg.out_dir / mp4_name, cfg.out_dir / meta_name, cfg.out_dir / thumb_name
            if mp4.exists() and meta_p.exists():
                meta = _parse_meta(meta_p, is_short)
                gemini_title_b = ""
                if not is_short:
                    mb = re.search(r"(?:^|\n)ALT TITLE:\s*\n([^\n]+)", meta_p.read_text(encoding="utf-8"))
                    if mb:
                        gemini_title_b = mb.group(1).strip()
                best_title, ranked = _auto_select_title(meta["title"], lang, is_short)
                if not is_short and gemini_title_b and gemini_title_b.lower() != meta["title"].lower():
                    title_a, title_b = meta["title"][:100], gemini_title_b[:100]
                    ranked = [{"text": title_a, "score": _score_kx_title(title_a)}, {"text": title_b, "score": _score_kx_title(title_b)}]
                else:
                    title_a = best_title[:100]
                    title_b = ranked[1]["text"][:100] if len(ranked) > 1 else ""
                if not is_short:
                    ab_summary[f"{lang}_titles"] = ranked
                meta["title"] = title_a
                if is_short and main_vid:
                    main_url = f"https://youtu.be/{main_vid}"
                    link_line = f"Poori kahani dekhein: {main_url}" if lang == "hi" else f"Watch the full story: {main_url}"
                    meta["description"] = f"{link_line}\n\n{meta['description']}"[:4900]
                use_sched = pub_iso if cfg.upload_privacy == "public" else ""
                vid = _upload_video(yt, cfg.upload_privacy, mp4, thumb, meta, lang, publish_at_iso=use_sched)
                sched_tag = f" (sched {use_sched[11:16]}Z)" if use_sched else ""
                links_log.append(f"{lang.upper()} {role_label}{sched_tag}: https://youtu.be/{vid}")
                if not is_short:
                    pl_name = "KahaaniX Hindi Stories" if lang == "hi" else "StoryVerseX Stories"
                    try:
                        pid = _ensure_playlist(yt, pl_name, f"Auto-curated {pl_name}")
                        if pid:
                            _add_to_playlist(yt, pid, vid)
                            print(f"  Added to playlist: {pl_name}", flush=True)
                    except Exception as e:
                        print(f"  (Playlist skipped: {e})", flush=True)
                    main_vid = vid
                    _upload_captions(yt, vid, cfg.out_dir / f"subtitles_{lang}.srt", lang)
                    if title_b:
                        try:
                            from ab_tester import register_test

                            ab_dir = Path("ab_thumbs")
                            ab_dir.mkdir(exist_ok=True)
                            tb_src = cfg.out_dir / f"thumbnail_{lang}_b.jpg"
                            ta_copy = ab_dir / f"{vid}_a.jpg"
                            tb_copy = ab_dir / f"{vid}_b.jpg"
                            if thumb.exists():
                                shutil.copy2(thumb, ta_copy)
                            if tb_src.exists():
                                shutil.copy2(tb_src, tb_copy)
                            register_test(
                                Path("ab_tests.json"), vid, lang, title_a, title_b,
                                str(ta_copy) if ta_copy.exists() else "",
                                str(tb_copy) if tb_copy.exists() else "",
                            )
                        except Exception as e:
                            print(f"  (A/B register skipped: {e})", flush=True)

    if ab_summary:
        (cfg.out_dir / "ab_variants.json").write_text(json.dumps(ab_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if links_log:
        Path("upload_links.txt").write_text("\n".join(links_log) + "\n", encoding="utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary and (links_log or ab_summary):
        with open(step_summary, "a", encoding="utf-8") as sf:
            sf.write(f"## KahaaniX — {cfg.episode_slug}\n")
            for ln in links_log:
                sf.write(f"- **{ln}**\n")
            if ab_summary:
                sf.write("\n### Auto-Selected A/B Titles\n```json\n" + json.dumps(ab_summary, indent=2, ensure_ascii=False) + "\n```\n")
