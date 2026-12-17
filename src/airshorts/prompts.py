"""Prompt templates for every Claude call."""

from __future__ import annotations

SYSTEM = (
    "You work on a pipeline that turns air-accident documentary episodes into short, factual, "
    "respectful vertical videos. Real people died in many of these accidents. Accuracy and "
    "restraint matter more than drama. Never invent facts, quotes or dialogue."
)

CASE = """Below is the transcript of a documentary episode about one air accident.

Extract the case file: the facts later steps will rely on. Use only what the transcript states. \
Where the transcript does not give a value, use an empty string or 0 rather than guessing. \
Dates are YYYY-MM-DD and timeline times are HH:MM (local time as given, or elapsed time if \
that is all the episode offers). Two fields describe how the aircraft looks, not what happened, \
and a captions-only transcript rarely states them: for `engines` (the number of engines on \
this aircraft type) and `livery_notes` (the airline's paint scheme in that year, for use as an \
image reference), fill them from what the episode says or, failing that, from general \
knowledge of the type and airline.

Also pick the beats: the three to six moments that would make the strongest 60-90 second \
short, ranked from 1 (strongest). Each beat has a title, a two-sentence summary and a \
one-line hook. Write the summary and hook in your own words, not the narrator's.

<transcript>
{transcript}
</transcript>"""

CROSSCHECK = """Compare the case file extracted from a documentary with independent reference \
text about the same accident.

For each of these fields, report whether the reference agrees: flight, date, aircraft.type, \
aircraft.airline, aircraft.engines, route.from, route.to, casualties.aboard, \
casualties.fatalities, cause_chain. Status is "match" when the reference confirms the value, \
"mismatch" when it states something different, and "unverified" when it does not address the \
field. Put the conflicting reference value in `note` for a mismatch. Set `source` to \
{source!r} for every entry.

<case_file>
{case}
</case_file>

<reference>
{reference}
</reference>"""

SCRIPT = """Write the narration for a 60-90 second vertical short about this accident.

You have the case file and the chosen angle only. You have not seen the documentary, and the \
script must be written fresh from these facts.

Rules:
- {min_words} to {max_words} words in total, as {min_lines} to {max_lines} lines. Each line is \
one shot: one or two sentences, 9 to 18 words, speakable in 4 to 8 seconds.
- Open on the hook. End on the cause and what changed afterwards.
- Every factual claim must come from the case file. No invented dialogue, quotes, thoughts or \
sensory detail presented as fact.
- Plain, calm, present-tense narration. No sensationalism, and nothing graphic about injuries \
or deaths.
- Write numbers the way a narrator would say them.
{blocked}{feedback}
<case_file>
{case}
</case_file>

<angle>
{beat}
</angle>"""

SCRIPT_BLOCKED = (
    "- These case file fields disagree with an independent source, so do not state them at "
    "all: {fields}.\n"
)

SCRIPT_FEEDBACK = "\nThe previous draft was rejected. Fix this:\n{feedback}\n"

FACTCHECK = """Check a narration script against its case file.

List every factual claim the script makes. For each, give the case file field that supports \
it as a dotted path (for example casualties.fatalities, aircraft.type, timeline, cause_chain) \
and whether the case file actually supports it. A claim with no support in the case file is \
`supported: false` with `field` set to "none". Be strict: a number, name, date or sequence of \
events that differs from the case file is unsupported.

<case_file>
{case}
</case_file>

<script>
{script}
</script>"""

SHOTS = """Plan one shot for each numbered narration line of a vertical (9:16) short. Every \
shot is an AI-generated still that an image-to-video model then animates for 4 to 8 seconds.

For each line return:
- `line`: the line number.
- `setting`: exterior, cockpit, cabin, ground or investigation.
- `image_prompt`: a complete description of the still. Name the aircraft type, airline livery, \
engine count and placement, time of day, weather, camera position and framing. Vertical \
framing. {style_planning}
- `motion_prompt`: what moves, and one simple camera move. Keep it physically plausible.
- `overlay`: for line 1 only, the flight and date, under 40 characters (for example \
"Coastal Air 204 · March 3, 1998"). An empty string for every other line. It may not be \
drawn at all, so never rely on it: the narration and captions carry the facts.

Rules that follow from AI video:
- No readable text anywhere in the image: no registrations, signs, instrument labels, \
newspapers or documents. Facts are carried by the narration, not by text in the picture.
- No maps, route lines or diagrams. Establish location with a wide shot.
- Restraint at impact. Do not show people in distress, injuries, bodies or the moment of \
impact. Convey it with exterior, distant or aftermath shots.
- No identifiable real people. Crew and passengers are seen from behind, in silhouette or as \
hands on controls.
- Vary the setting and framing so consecutive shots do not look alike.

<case_file>
{case}
</case_file>

<lines>
{lines}
</lines>"""

VISUAL = """You are checking one AI-generated video clip for a short about a real air accident.

{ref_note}The last three images are frames from the start, middle and end of the clip.

The aircraft must be: {aircraft}.
The shot is meant to show: {image_prompt}
Setting: {setting}
Intended visual style: {style_look}

Fail the clip if any frame shows the wrong aircraft type, the wrong number or placement of \
engines, a livery that clearly differs from the references, warped or melting geometry, extra \
or missing wings or tail surfaces, garbled readable text, graphic content, or a visual style \
that clearly differs from the intended one. Ignore small differences in lighting and angle, \
and judge the aircraft at the level of detail the style allows. For shots with no aircraft \
in view, judge only warping, garbled text, graphic content and style. List each problem \
briefly in `issues`."""

TONE = """Review a finished short about a real air accident before a human approves it.

Flag it if the script or any frame contains graphic content (injuries, bodies, people in \
visible distress), invented dialogue or quotes, speculation presented as fact, or a tone that \
is sensational or disrespectful to victims. List each problem in `issues`. The images are one \
frame from each shot, in order.

<script>
{script}
</script>"""

PUBLISH = """Write the upload metadata for this short.

- `title`: under 70 characters, factual, no clickbait and no all-caps.
- `description`: two or three sentences naming the flight, date and cause, ending with the \
line "Visuals are AI-generated reconstructions."
- `tags`: 8 to 12 lowercase tags.

<case_file>
{case}
</case_file>

<script>
{script}
</script>"""


FRAMES = """The images are contact sheets of frames sampled from a documentary episode about \
{flight}. The frames are numbered 1 to {total}; each number is in the top-left corner of its frame.

Choose reference frames for an illustrator, who will draw new images and needs to see what \
the real aircraft looked like. For each target below, pick up to {count} frames, best first, \
that most clearly show what the target describes: the accident aircraft ({aircraft}) from \
outside, its flight deck or its cabin. Prefer sharp, well-lit frames where the subject fills \
the frame and the view matches the target.

Never pick interviews, faces in close-up, title cards, maps, documents, frames dominated by \
on-screen text, or a clearly different aircraft. Return an empty list for a target when no \
frame fits: a wrong reference is worse than none.

<targets>
{targets}
</targets>"""

# Added to a keyframe prompt when screenshots from the episode were matched to the shot.
FRAME_RECREATE = (
    " The last {n} attached image(s) are screenshots from the documentary, best match first. "
    "Recreate the first one as this shot, redrawn in the style described: keep its framing, "
    "camera angle and what it shows of the aircraft, adapted to vertical 9:16. Match the "
    "aircraft's shape, engine placement, paint scheme and interior layout exactly. Leave out "
    "any recognisable faces, captions, logos and watermarks, and nothing may look like a "
    "photograph or a copy of the screenshot's pixels."
)

# Added to a reference still's prompt when frames from the episode are attached.
FRAME_REFS = (
    " The attached documentary frames show the real aircraft: match its shape, proportions, "
    "engine placement, paint scheme and interior layout. Draw a new image in the style "
    "described; do not copy the frames' composition, people, captions, logos or watermarks."
)
