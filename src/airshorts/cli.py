"""Command line: ingest, script, render, review, publish, run to chain them, models and ui."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from . import pipeline, video_models
from .config import load_config
from .context import Context, build_context
from .db import BudgetExceeded
from .steps.render import Held


def _use_video_model(click_ctx: click.Context, _param: click.Parameter, name: str | None):
    if name:
        try:
            click_ctx.obj.cfg.use_video_model(name)
        except ValueError as e:
            raise click.BadParameter(str(e)) from e


# Accepted before the command or after it: `airshorts --video-model X run ...` or
# `airshorts run ... --video-model X`.
video_model_option = click.option(
    "--video-model", metavar="NAME", expose_value=False, callback=_use_video_model,
    help="Image-to-video model for this run, e.g. muse-video-2. `airshorts models` lists "
         "them. Wins over airshorts.toml and the web app's choice, and is not saved.")


@click.group()
@click.option("--config", "config_path", type=click.Path(exists=True, path_type=Path),
              help="Configuration file (default: ./airshorts.toml).")
@click.option("--offline", is_flag=True,
              help="Use built-in stand-ins for Claude, fal and Whisper. No keys, no cost.")
@click.option("--video-model", metavar="NAME",
              help="Image-to-video model for this run. `airshorts models` lists them.")
@click.pass_context
def main(click_ctx: click.Context, config_path: Path | None, offline: bool,
         video_model: str | None) -> None:
    """Turn a documentary episode into a 60-90 second all-AI short."""
    cfg = load_config(config_path, offline=offline or None)
    click_ctx.obj = build_context(cfg, log=click.echo)
    _use_video_model(click_ctx, None, video_model)


transcript_option = click.option(
    "--transcript", "transcript_file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Start from this file instead of downloading from SOURCE: captions (.vtt, .srt, "
         ".json3), a transcript (.txt, .json) or audio/video for Whisper.")

video_option = click.option(
    "--video", "video_file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The episode's video file. Frames from it become references for the aircraft "
         "stills and keyframes, which are redrawn in the configured style.")


def guarded(fn):
    """Turn the pipeline's expected stops into a clear message and exit code."""
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (Held, pipeline.NotApproved) as e:
            click.echo(f"Waiting on you: {e}")
            sys.exit(2)
        except BudgetExceeded as e:
            click.echo(f"Stopped: {e}", err=True)
            sys.exit(3)
        except KeyError as e:
            raise click.ClickException(str(e.args[0])) from e
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


@main.command()
@click.argument("source")
@click.option("--id", "episode_id", help="Episode id (default: derived from the URL or file).")
@transcript_option
@video_option
@click.pass_obj
@guarded
def ingest(ctx: Context, source: str, episode_id: str | None,
           transcript_file: Path | None, video_file: Path | None) -> None:
    """Steps 1-3: fetch the transcript, extract the case file, cross-check it."""
    ep = pipeline.ingest(ctx, source, episode_id, transcript_file, video_file)
    click.echo(f"Episode {ep.id} is ready: {ep.dir}")
    for beat in ep.load_beats():
        click.echo(f"  beat {beat.rank}: {beat.title}")


@main.command()
@click.argument("url")
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), default=Path("fetched"),
              show_default=True, help="Folder for the captions and video.")
@click.option("--max-height", default=480, show_default=True,
              help="Tallest video to download. Frames are only references, so small is fine.")
@click.option("--no-video", is_flag=True, help="Captions only.")
def fetch(url: str, out: Path, max_height: int, no_video: bool) -> None:
    """Download an episode's captions and video. Run it where YouTube allows downloads."""
    from .steps.fetch import fetch_episode

    try:
        got = fetch_episode(url, out, max_height, video=not no_video, log=click.echo)
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e
    for kind, path in got.items():
        if path:
            click.echo(f"{kind}: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    flags = "".join(f" --{flag} {path}" for flag, path in
                    (("transcript", got["captions"] or got["video"]), ("video", got["video"]))
                    if path)
    click.echo(f"Next: airshorts run {url}{flags}")


@main.command()
@click.argument("episode")
@click.option("--beat", default=1, show_default=True, help="Which ranked beat to build on.")
@click.option("--short", "short_id", help="Continue an existing short instead of starting one.")
@click.pass_obj
@guarded
def script(ctx: Context, episode: str, beat: int, short_id: str | None) -> None:
    """Steps 4-5: write the script and shot list, build the reference pack."""
    short = pipeline.script(ctx, episode, beat, short_id)
    click.echo(f"{short.id} is waiting on approval 1. Run `airshorts review`.")


@main.command()
@click.argument("short")
@video_model_option
@click.pass_obj
@guarded
def render(ctx: Context, short: str) -> None:
    """Steps 6-11: narration, keyframes, clips, checks and assembly."""
    click.echo(f"Video model: {_model_line(ctx.cfg.video.profile())}")
    result = pipeline.render(ctx, short)
    click.echo(f"{result.id} is waiting on approval 2: {result.final}")


@main.command()
@click.argument("short")
@click.option("--url", "urls", multiple=True, metavar="PLATFORM=URL",
              help="Record where it was posted, e.g. --url youtube=https://...")
@click.pass_obj
@guarded
def publish(ctx: Context, short: str, urls: tuple[str, ...]) -> None:
    """Step 12: write the upload metadata and record post URLs."""
    pairs = {}
    for item in urls:
        platform, sep, url = item.partition("=")
        if not sep:
            raise click.BadParameter(f"expected PLATFORM=URL, got {item!r}")
        pairs[platform] = url
    result = pipeline.publish(ctx, short, pairs)
    click.echo(f"Upload {result.final} by hand with the title, description and tags in "
               f"{result.publish}.\nMark it as AI-generated on the platform, then record the "
               f"link with: airshorts publish {short} --url youtube=<link>")


@main.command()
@click.argument("source")
@click.option("--id", "episode_id", help="Episode id (default: derived from the URL or file).")
@click.option("--beat", default=1, show_default=True)
@transcript_option
@video_option
@video_model_option
@click.pass_obj
@guarded
def run(ctx: Context, source: str, episode_id: str | None, beat: int,
        transcript_file: Path | None, video_file: Path | None) -> None:
    """Chain every step up to the next approval. Run it again after approving."""
    click.echo(f"Video model: {_model_line(ctx.cfg.video.profile())}")
    click.echo(pipeline.run(ctx, source, episode_id, beat, transcript_file, video_file))


def _model_line(m: video_models.VideoModel) -> str:
    note = f" ({m.note})" if m.note else ""
    return f"{m.key}: {m.price_note()}, clips of {video_models.seconds_note(m.seconds)}{note}"


@main.command()
@click.pass_obj
def models(ctx: Context) -> None:
    """List the image-to-video models and today's price of each, cheapest first."""
    current = ctx.cfg.video.profile()
    def per_second(m: video_models.VideoModel) -> float:
        return m.price(m.seconds_for(5)) / m.seconds_for(5)

    known = sorted(video_models.MODELS.values(), key=per_second)
    for m in known if current in known else [current, *known]:
        click.echo(("* " if m.key == current.key else "  ") + _model_line(m))
    click.echo("\n* is the model in use. Prices are for a silent clip, 720p unless "
               "noted; a short has about 14 clips.\nChoose one for a run with "
               "--video-model NAME, or for every run with [video] model in airshorts.toml.")


def _serve(ctx: Context, port: int, open_browser: bool) -> None:
    from .ui import make_server

    server, _ = make_server(ctx, port)
    url = f"http://127.0.0.1:{port}/"
    click.echo(f"Air Disaster Shorts is at {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


@main.command()
@click.option("--port", default=8765, show_default=True)
@click.option("--no-browser", is_flag=True, help="Do not open the page in a browser.")
@click.pass_obj
def ui(ctx: Context, port: int, no_browser: bool) -> None:
    """Open the local web app: start runs, watch steps, approve, see costs."""
    _serve(ctx, port, not no_browser)


@main.command()
@click.option("--port", default=8765, show_default=True)
@click.pass_obj
def review(ctx: Context, port: int) -> None:
    """Same as `ui`, without opening a browser."""
    _serve(ctx, port, False)


@main.command()
@click.argument("short")
@click.option("--note", default="")
@click.pass_obj
@guarded
def approve(ctx: Context, short: str, note: str) -> None:
    """Approve whatever SHORT is waiting on, without the review page."""
    click.echo(f"Approval {pipeline.approve(ctx, short, note)} given for {short}.")


@main.command()
@click.argument("short")
@click.option("--note", default="", help="What to change.")
@click.option("--shots", default="", help="Final cut only: shots to redo, e.g. s03,s07.")
@click.pass_obj
@guarded
def reject(ctx: Context, short: str, note: str, shots: str) -> None:
    """Reject whatever SHORT is waiting on."""
    ids = [s.strip() for s in shots.split(",") if s.strip()]
    gate = pipeline.reject(ctx, short, note, ids)
    click.echo(f"Approval {gate} rejected for {short}. Run it again to redo the work.")


@main.command()
@click.argument("short")
@click.argument("shot_id")
@click.option("--accept", "action", flag_value="accept", help="Keep the held shot as it is.")
@click.option("--retry", "action", flag_value="retry", help="Give it a fresh set of attempts.")
@click.option("--note", default="", help="With --retry: what to fix.")
@click.pass_obj
@guarded
def shot(ctx: Context, short: str, shot_id: str, action: str | None, note: str) -> None:
    """Decide what happens to a shot that failed its checks three times."""
    if action is None:
        raise click.UsageError("Pass --accept or --retry.")
    target = ctx.short(short)
    if action == "accept":
        pipeline.accept_shot(ctx, target, shot_id)
    else:
        pipeline.retry_shots(ctx, target, [shot_id], note)
    click.echo(f"{shot_id}: {action}. Run `airshorts render {short}` to continue.")


@main.command()
@click.argument("short", required=False)
@click.pass_obj
def status(ctx: Context, short: str | None) -> None:
    """Show each short's steps, shots, approvals and spend."""
    rows = [ctx.db.short(short)] if short else ctx.db.shorts()
    if not rows or rows[0] is None:
        click.echo("No shorts found.")
        return
    for row in rows:
        sid = row["id"]
        gates = ", ".join(f"approval {g}: {ctx.db.approval_status(sid, g) or 'not reached'}"
                          for g in (1, 2))
        click.echo(f"{sid}  (${ctx.db.spent(sid):.2f} spent)  {gates}")
        for step in ctx.db.steps(row["episode_id"]) + ctx.db.steps(sid):
            detail = f"  {step['detail']}" if step["detail"] else ""
            click.echo(f"  {step['step']:<13}{step['status']}{detail}")
        shots = ctx.db.shot_rows(sid)
        if shots:
            click.echo("  shots: " + " ".join(f"{s['shot_id']}={s['status']}" for s in shots))


@main.command()
@click.argument("short", required=False)
@click.pass_obj
def costs(ctx: Context, short: str | None) -> None:
    """Print the cost log: one line per API call."""
    total = 0.0
    for c in ctx.db.costs(short):
        total += c["cost_usd"]
        cached = " (cached)" if c["cached"] else ""
        click.echo(f"{c['ts']}  {c['short_id'] or c['episode_id']:<16}{c['step']:<13}"
                   f"{c['model']:<44}{c['units']:>9.0f} {c['unit']:<7}${c['cost_usd']:.4f}{cached}")
    click.echo(f"Total: ${total:.2f}")
