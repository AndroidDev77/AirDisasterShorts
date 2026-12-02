"""Step 3: cross-check the case file against Wikipedia or report text."""

from __future__ import annotations

import httpx

from .. import prompts
from ..context import Context
from ..db import Scope
from ..models import CaseFile, Crosscheck, CrosscheckResult
from ..store import EpisodeDir

FIELDS = ["flight", "date", "aircraft.type", "aircraft.airline", "aircraft.engines", "route.from",
          "route.to", "casualties.aboard", "casualties.fatalities", "cause_chain"]
WIKI_API = "https://en.wikipedia.org/w/api.php"


def fetch_wikipedia(case: CaseFile, client: httpx.Client | None = None) -> tuple[str, str] | None:
    """Find the accident's Wikipedia article and return its plain text and URL."""
    client = client or httpx.Client(timeout=30, headers={"User-Agent": "airshorts/0.1"})
    query = f"{case.aircraft.airline} {case.flight} {case.date[:4]} accident"
    search = client.get(WIKI_API, params={
        "action": "query", "list": "search", "srsearch": query, "srlimit": 1, "format": "json"})
    search.raise_for_status()
    hits = search.json().get("query", {}).get("search", [])
    if not hits:
        return None
    title = hits[0]["title"]
    page = client.get(WIKI_API, params={
        "action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
        "format": "json", "redirects": 1})
    page.raise_for_status()
    pages = page.json().get("query", {}).get("pages", {})
    text = next(iter(pages.values()), {}).get("extract", "")
    if not text:
        return None
    return text, f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"


def crosscheck(ctx: Context, ep: EpisodeDir) -> None:
    case = ep.load_case()
    # Report text you drop into sources/ is checked first; Wikipedia is the fallback.
    local = sorted(ep.sources.glob("*.txt")) if ep.sources.exists() else []
    reference: tuple[str, str] | None = None
    if local:
        reference = ("\n\n".join(p.read_text() for p in local),
                     ", ".join(f"sources/{p.name}" for p in local))
    else:
        try:
            reference = ctx.fetch_reference(case)
        except httpx.HTTPError as e:
            ctx.log(f"Could not fetch reference text ({e}); facts stay unverified.")
    if reference is None:
        case.crosscheck = [Crosscheck(field=f, status="unverified") for f in FIELDS]
    else:
        text, source = reference
        result = ctx.llm.ask(
            Scope(ep.id), "crosscheck", system=prompts.SYSTEM,
            prompt=prompts.CROSSCHECK.format(case=case.facts_json(), reference=text,
                                             source=source),
            schema=CrosscheckResult)
        case.crosscheck = result.entries
    ep.save_case(case)
    for field in case.mismatched_fields():
        ctx.log(f"Cross-check mismatch on {field}: the script will not state it.")
