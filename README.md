# Air Disaster Shorts

A command-line tool that turns one air-accident documentary episode into a 60-90 second
vertical short in which every shot is AI-generated, drawn as a cartoon by default.

Claude reads the transcript, writes the case file, script, shot list and prompts, and checks
frames. fal generates the stills, the video clips and the ElevenLabs narration. Everything
else runs on your machine with FFmpeg, Whisper and SQLite. You approve twice: the script and
aircraft reference pack before any video is generated, and the final cut before publishing.

## Install

Python 3.11 or newer, plus `ffmpeg` and `ffprobe` on your PATH.

```bash
pip install -e ".[local]"      # [local] adds faster-whisper and yt-dlp
export ANTHROPIC_API_KEY=...   # Claude
export FAL_KEY=...             # fal
export OPENROUTER_API_KEY=...  # only for a video model on OpenRouter
cp config.example.toml airshorts.toml
```

## Try it without keys

`--offline` swaps Claude, fal, Whisper and Wikipedia for built-in stand-ins. It costs nothing
and produces real files, so you can walk through the whole workflow first. The video is test
patterns and the case is an invented flight.

```bash
airshorts --offline ui    # then paste any URL into "Start a short"
```

## The web app

```bash
airshorts ui            # opens http://127.0.0.1:8765
```

Everything can be done from this page:

- **Start a short** from an episode URL, or choose a captions or audio file to start from
  instead of downloading. Give the path to the episode's video file as well to have the
  aircraft drawn from its frames. It runs to the first approval.
- **Watch it work.** Each short has a step tracker for the twelve steps and both approvals,
  and a live run log. The page updates by itself while a run is going.
- **Approve or reject.** Approving continues straight into the next steps. Rejecting the
  script with a note rewrites it; rejecting the final cut with shots ticked redoes those shots.
- **Decide held shots**, continue a run that stopped (a failed step, the spending cap), and
  start another short from a different beat of the same episode.
- **See the cost** per step against the cap, with paid calls and cache hits counted.
- **Publish**: the title, description and tags to paste, and a form to record the post link.

Runs happen in the background, one at a time. The app listens on your machine only, and its
forms carry a per-session token so no other site can post to it. If you stop the app during a
run, the step shows as interrupted and Continue resumes it.

## From the terminal

```bash
airshorts run <episode-url>     # steps 1-5, then stops for approval 1
airshorts approve <short>       # or use the web app
airshorts run <episode-url>     # steps 6-11, then stops for approval 2
airshorts approve <short>
airshorts run <episode-url>     # step 12: writes publish.json
```

`run` always picks up where the last run stopped. The source can also be a local file:
captions (`.vtt`, `.srt`, YouTube `.json3`), a transcript (`.txt`, `.json`) or audio/video for
Whisper to transcribe.

### When YouTube refuses the download

YouTube often answers cloud servers with "Sign in to confirm you're not a bot". Fetch the
episode on a machine where it works, such as a home computer, then start from the files. The
episode keeps its URL, so later runs need only the URL.

```bash
airshorts fetch <episode-url> --out fetched     # captions and a 480p mp4, via yt-dlp
airshorts run <episode-url> --transcript fetched/<id>.en.json3 --video fetched/<id>.mp4
```

`fetch` prints the exact `run` command for what it downloaded. `--no-video` fetches captions
only.

No captions? Pass the video as `--transcript` and Whisper transcribes it. In the web app, choose the file under **Start a short**. A file is
only read when the episode has no transcript yet; delete `transcript.json` to replace one.

| Command | Does |
| --- | --- |
| `fetch <url> [--out DIR] [--no-video]` | download captions and video where YouTube allows it |
| `ingest <url> [--transcript FILE] [--video FILE]` | 1 fetch transcript, 2 extract case file and beats, 3 cross-check facts |
| `script <episode> [--beat N]` | 4 write script and shot list, 5 build the reference pack |
| `render <short> [--video-model NAME]` | 6 narration, 7 align, 8 keyframes, 9 clips, 10 checks, 11 assemble |
| `ui` | the web app (`review` is the same without opening a browser) |
| `approve <short>` / `reject <short> [--note ..] [--shots s03,s07]` | the same decisions from the terminal |
| `shot <short> <shot> --accept` or `--retry` | decide a shot that failed three attempts |
| `publish <short> [--url youtube=...]` | 12 write upload metadata, record post URLs |
| `run <url> [--transcript FILE] [--video FILE] [--video-model NAME]` | chain everything up to the next approval |
| `models` | list the image-to-video models and their prices |
| `status [short]`, `costs [short]` | step, shot and approval state; the cost log |

## How it behaves

- **Transcript firewall.** The script step is given the case file and beats only, so the
  script is written fresh. A test asserts the transcript never reaches those prompts.
- **Fact check.** Every script claim is matched to a case file field. Unsupported claims, and
  claims on a field the cross-check disputes, send the script back for a rewrite (twice at
  most, then the step fails with the reasons).
- **Narration first.** Shot timings come from the real narration, so each clip is requested at
  the next whole second above its shot (4 second minimum) and trimmed locally.
- **Checks.** Free local checks (ffprobe, black and frozen frames) run first. Only clips that
  pass go to the paid vision check, which compares three frames with the reference pack. A
  technical failure regenerates the clip; a visual failure regenerates keyframe and clip.
- **Retry limit.** A shot gets three attempts, then is held for you. Failed attempts are kept
  in `attempts/`.
- **Rejecting.** Rejecting approval 1 with a note rewrites the script with that note.
  Rejecting approval 2 with shots ticked sends only those shots back to step 8.
- **Resumable.** SQLite records every step and shot. Each step skips itself when it is done
  and its output file still exists; delete an output to redo that step.
- **Caching.** API results are stored under a hash of the model and inputs. Rerunning with
  unchanged prompts costs nothing. Retries use a new key, so they are fresh generations.
- **Spending cap.** Before each paid call the logged spend for the short plus the cost of the
  call is compared with `spending_cap_per_short`. The run stops if it would go over. Raise
  the cap and run again to continue.
- **Cost log.** Every call is logged with its units and cost: `airshorts costs <short>`.
- **No text from the model.** Prompts forbid readable text, maps and graphic content. The
  narration and captions carry the facts. No fact label is drawn over the shots unless you
  set `[output] overlays` to `"first"` (opening shot only) or `"all"`.

## Files

```
data/
  state.db                 run state and cost log
  cache/                   API results by hash
  uploads/                 captions and audio files chosen in the web app
  episodes/<episode-id>/
    transcript.json  case.json  beats.json
    refs/                  reference stills; put real photos in refs/input/ to guide them
    video.json  frames/    where the episode video is, and the frames sampled from it
    sources/               optional *.txt report text to cross-check against (else Wikipedia)
    shorts/<short-id>/
      script.md  shots.json  narration.wav  words.json
      keyframes/  clips/  attempts/  checks.json  final.mp4  publish.json
```

`shots.json` is what gets narrated and generated. To change a line or a prompt by hand, edit
it there before approving. To redo a reference still, delete it and run `script` again.

## Frames from the episode video

Without help the image model draws the aircraft from the case file's description, and can get
the type wrong. Give the pipeline the episode's video file and it works from the real pictures:

```bash
airshorts run <episode-url> --transcript captions.en.vtt --video episode.mp4
airshorts run episode.mp4      # a video source is transcribed and used for frames
```

- FFmpeg samples up to 200 frames, just after scene changes, into `frames/`. This is local
  and free, and takes a few minutes for a full episode.
- Claude looks at numbered contact sheets of those frames and picks the ones that best show
  the aircraft from outside, the flight deck and the cabin, and then up to two frames for
  each shot. That is two small Claude calls per short. Interviews, faces, title cards and
  on-screen text are never picked.
- The frames picked for the four views are attached when the reference stills are generated,
  so the aircraft is drawn from the real pictures.
- Each shot's keyframe is a recreation of its best-matching screenshot: same framing and
  aircraft, redrawn in the configured style, without faces, captions, logos or watermarks.
  The video model then animates that keyframe. A shot with no matching screenshot is drawn
  from its prompt and the reference stills.

**No frame from the episode is put in the short.** Everything on screen is still generated.
The picked frames are uploaded to fal and the contact sheets to Claude. The file itself is
not copied; `video.json` records where it is. The picks are in `frames/index.json` and in each
shot's `frames` in `shots.json`, and can be edited by hand before approving.

Without a video, stills are generated from the case file as before. To add a video to an
episode that already has reference stills, pass `--video`, delete the stills in `refs/` and
start a new short. Limits and counts are under `[frames]` in `airshorts.toml`.

## Video model

Each keyframe is animated by one image-to-video model, on fal or on OpenRouter. Choose it for
one run on the command line:

```
airshorts models                                   # every model with today's price
airshorts run <episode-url> --video-model muse-video-2
airshorts render twa-841-01 --video-model veo-3.1-lite
```

`--video-model` is not saved, so pass it again each time you continue that short; a run
without it goes back to the saved choice. To choose a model for every run, pick it on the web
app's dashboard or set `[video] model` in `airshorts.toml`. The command line wins over the web
app's choice, which wins over the file.

| Name | Price (silent clip, 720p) | Clip lengths | Notes |
| --- | --- | --- | --- |
| `kling-2.6-pro` (default) | $0.07 per second | 5 or 10 seconds |  |
| `kling-2.5-turbo` | $0.042 per second | 5 or 10 seconds |  |
| `kling-3.0-standard` | $0.084 per second | 3 to 15 seconds |  |
| `kling-3.0-pro` | $0.112 per second | 3 to 15 seconds |  |
| `kling-4.0-flash` | $0.094 per second | 3 to 20 seconds |  |
| `kling-4.0` | $0.157 per second | 3 to 30 seconds |  |
| `kling-4.5-preview` | $0.197 per second | 3 to 45 seconds | 1080p only |
| `muse-video-2` | $0.08 per second; 50% off until 1 Jan 2027 | 4 to 30 seconds |  |
| `veo-3.1-lite` | $0.03 per second | 4, 6 or 8 seconds |  |
| `veo-3.1-fast` | $0.1 per second | 4, 6 or 8 seconds |  |
| `veo-3.1` | $0.2 per second | 4, 6 or 8 seconds |  |
| `gemini-omni-flash-1.2` | $0.0819 per second plus $0.01 per clip | 3 to 15 seconds | the fee allows for its input tokens |
| `seedance-2.0-mini` | $0.1547 per second | 4 to 15 seconds |  |
| `seedance-2.0-fast` | $0.2419 per second | 4 to 15 seconds |  |
| `seedance-2.5-flash` | $0.3024 per second | 4 to 30 seconds |  |
| `seedance-2.5` | $0.473 per second | 4 to 30 seconds |  |
| `wan-3.0` | $0.1 per second | 2 to 30 seconds |  |
| `wan-3.0-prime` | $0.14 per second | 2 to 30 seconds |  |
| `happy-wan` | $0.1 per second; 50% off until 14 Jan 2027 | 2 to 45 seconds |  |
| `happy-wan-prime` | $0.14 per second; 50% off until 14 Jan 2027 | 2 to 45 seconds |  |
| `flux-3.1-video-fast` | $0.1 per second; 50% off until 23 Dec 2026, then 25% off until 6 Jan 2027 | 5 to 20 seconds |  |
| `flux-3.1-video` | $0.12 per second; 50% off until 23 Dec 2026, then 25% off until 6 Jan 2027 | 5 to 20 seconds |  |
| `pixverse-v6` | $0.045 per second | 1 to 15 seconds |  |
| `pixverse-v7` | $0.071 per second | 3 to 60 seconds |  |
| `hailuo-2.3-standard` | $0.28 per 6s clip, $0.56 per 10s clip | 6 or 10 seconds |  |
| `h3-max-turbo` | $0.04 per second | 1 to 15 seconds | 768p, its nearest size to 720p |
| `h3-max` | $0.08 per second | 1 to 15 seconds | 768p, its nearest size to 720p |
| `grok-imagine-1.5-lite` | $0.03 per second plus $0.01 per clip | 1 to 15 seconds |  |
| `grok-imagine-1.5` | $0.14 per second plus $0.01 per clip | 1 to 15 seconds |  |
| `ltx-2.5-fast` | $0.09 per second | 6, 8, 10, 12, 14, 16, 18 or 20 seconds |  |
| `ltx-2.5-pro` | $0.12 per second | 6, 8 or 10 seconds |  |
| `vidu-q4` | $0.095 per second | 3 to 16 seconds |  |
| `magi-2` | $0.1 per second | 4 to 30 seconds | 1080p only |
| `ray-3.2` | $0.30 per 5s clip | 5 seconds | 5-second clips only |
| `openrouter-grok-imagine-video-1.5-lite` | $0.03 per second plus $0.01 per clip | 1 to 15 seconds | on OpenRouter, checked 2026-12-02 |
| `openrouter-seedance-2.0-mini` | $0.0756 per second | 4 to 15 seconds | on OpenRouter, checked 2026-12-02 |
| `openrouter-wan-3.0` | $0.10 per second | 2 to 30 seconds | on OpenRouter, checked 2026-12-02 |
| `openrouter-seedance-2.0-fast` | $0.121 per second | 4 to 15 seconds | on OpenRouter, checked 2026-12-02 |
| `openrouter-seedance-2.5-flash` | $0.1512 per second | 4 to 30 seconds | on OpenRouter, checked 2026-12-02 |
| `openrouter-seedance-2.5` | $0.2311 per second | 4 to 30 seconds | on OpenRouter, checked 2026-12-02 |

Each model is sent its own argument names, and the cost log and spending cap use its price.
While fal has a model on sale the sale price is used, and the list price from the day the sale
ends. Sales and prices were read from fal on 2026-12-17; fal can change them, so compare the
cost log with your fal bill.
A shot gets the shortest clip that covers it and FFmpeg trims the rest, so a 6-second shot
costs 10 seconds on Kling 2.6. A shot longer than the model's longest clip holds its last frame.
Models with no resolution or aspect setting follow the vertical keyframe.

Any other fal image-to-video endpoint can be given by its id, with `price_per_second`,
`min_seconds` and `max_seconds` beside it; it is sent Seedance's argument names. For another
OpenRouter model, give its slug and add `provider = "openrouter"`.

### OpenRouter

An OpenRouter model needs `OPENROUTER_API_KEY` in the environment and credit on that account
(OpenRouter adds a 5.5% fee when you buy credit, which the prices above leave out). `FAL_KEY`
is still needed: fal draws the stills and the narration, and the keyframe is uploaded to fal
so OpenRouter can fetch it as the clip's first frame.

OpenRouter bills Seedance by frame size, so its "from" prices are for 480p and the 720p
prices above are higher. The spending cap is checked against the prices above before a clip
is submitted, and the cost log then records what OpenRouter reports it charged. OpenRouter
may charge for a job that fails, and such a charge is not in the log. Kling is not offered on
OpenRouter.

## Visual style

Every reference still, keyframe and clip is drawn in one style, set in `airshorts.toml`:

```toml
[style]
name = "cartoon"      # the default; or "flat" or "realistic"
# look = "..."        # optional: describe your own look instead of the preset's
```

- `cartoon` is a bold 2D look made for Shorts: thick outlines, saturated colours, dramatic
  lighting, and one large subject kept clear of the caption and button areas. The shot planner
  is also told to vary camera angles and to open on the most striking image.
- `flat` is the calmer flat-colour explainer look that was the default before.
- `realistic` is a photoreal documentary look.

The style changes how things are drawn, not what may be shown: no readable text, no maps and
restraint at impact apply to every style, and the cartoon look is kept serious, not comedic.
The check on each clip also fails a clip that comes out in a clearly different style.

A style change applies to what is generated next. For an episode that already has reference
stills or a shot list in another style, delete the stills in `refs/` and start a new short so
the references, prompts and clips all match.

## Sound library

Optional. Put licensed audio under `sounds/`:

```
sounds/music/*.mp3|wav           one bed per short, looped under the voice
sounds/sfx/<setting>*.mp3|wav    ambience per setting: exterior, cockpit, cabin, ground, investigation
```

Without it the final cut has narration only. Any audio the video model returns is discarded.

## Not verified yet

The first paid run (December 2026) confirmed the fal argument names, the model ids, the
`Brian` voice and the Claude calls as they are in the code. Still unconfirmed:

- The prices in `airshorts.toml` (`price_per_image`, `price_per_second`,
  `price_per_1k_chars`). The cost log and the spending cap use them, so compare the log with
  your fal and Claude bills.
- The video models' argument names, clip lengths and prices were read from fal's public
  schemas and model pages on 2026-12-17. Only Kling 2.6 Pro and Seedance 2.0 Fast have been
  run for real, so watch the first clip from any other model.
- OpenRouter: the request, the job statuses and the prices were read from its video guide,
  API reference and public model catalog on 2026-12-02. No OpenRouter clip has been generated
  yet. In particular, whether it accepts a fal upload link as the first frame is untested.
- The Wikipedia cross-check from a cloud server: Wikipedia answered 429 there, and the facts
  stayed "unverified". Put report text in `sources/` to check against instead.

Anything a model needs beyond the defaults can be added with `extra_args` in its config
section. Uploading through the YouTube and TikTok APIs is not built; publishing is manual.

## Development

```bash
pip install -e ".[dev]"
pytest          # needs ffmpeg; runs the full pipeline against the stand-ins
ruff check src tests
```
