"""Download an episode's captions and video with yt-dlp, for a machine YouTube does not block.

The cloud is usually refused ("Sign in to confirm you're not a bot"), so this runs on a home
computer and the two files are handed to `airshorts run --transcript ... --video ...`.
"""

from __future__ import annotations

from pathlib import Path

from .transcript import _yt_dlp, episode_id_for

CAPTION_SUFFIXES = (".json3", ".srt", ".vtt")


def fetch_episode(url: str, out: Path, max_height: int = 480, video: bool = True,
                  yt_dlp=_yt_dlp, log=print) -> dict[str, Path | None]:
    """Write captions and, unless `video` is off, an mp4 into `out`. Returns what arrived."""
    out.mkdir(parents=True, exist_ok=True)
    name = episode_id_for(url)
    yt_dlp(["--skip-download", "--write-subs", "--write-auto-subs", "--sub-langs", "en.*",
            "--sub-format", "json3/srt/vtt", "-o", str(out / name), url])
    found = sorted((p for p in out.glob(f"{name}.*") if p.suffix in CAPTION_SUFFIXES),
                   # Prefer the uploader's captions over the "-orig" auto track, then json3.
                   key=lambda p: ("orig" in p.name, CAPTION_SUFFIXES.index(p.suffix), p.name))
    captions = found[0] if found else None
    if captions is None:
        log("This episode has no English captions. Pass the video as --transcript and "
            "Whisper transcribes it.")
    episode = None
    if video:
        # One mp4 no taller than max_height: the frames are only references for the stills.
        h = max_height
        yt_dlp(["-f", f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/b[height<={h}][ext=mp4]/"
                      f"b[height<={h}]",
                "--merge-output-format", "mp4", "-o", str(out / f"{name}.%(ext)s"), url])
        videos = [p for p in out.glob(f"{name}.*") if p.suffix in {".mp4", ".mkv", ".webm"}]
        episode = videos[0] if videos else None
    return {"captions": captions, "video": episode}
