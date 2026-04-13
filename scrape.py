"""
Wikipedia Vital Articles Structured Dataset Builder

Saves to HuggingFace Hub after each level (and each topic within levels 4-5).
Each level/topic becomes a named config on the Hub:
  - level_1, level_2, level_3
  - level_4_people, level_4_history, ...
  - level_5_people, level_5_history, ...

Usage:
    uv run scrape.py --repo narendra747/structured-vitals
    uv run scrape.py --repo narendra747/structured-vitals --only level_1 level_2 level_3
"""

import requests
import json
import time
import re
import logging
import argparse
from pathlib import Path
from typing import Optional
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from datasets import Dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "VitalArticlesDataset/1.0 (research; contact@example.com)"}

LEVEL_4_TOPICS = [
    "People", "History", "Geography", "Arts", "Everyday life",
    "Philosophy and religion", "Society and social sciences",
    "Biology and health sciences", "Physical sciences", "Technology", "Mathematics",
]

LEVEL_5_TOPICS = {
    "People": [
        "Writers and journalists",
        "Artists, musicians, and composers",
        "Entertainers, directors, producers, and screenwriters",
        "Philosophers, historians, political and social scientists",
        "Religious figures",
        "Politicians and leaders",
        "Military personnel, revolutionaries, and activists",
        "Scientists, inventors, and mathematicians",
        "Sports figures",
        "Miscellaneous",
    ],
    "History": None,  # single page, no subpages
    "Geography": [
        "Technical", "Physical", "Regions and countries", "Cities",
    ],
    "Arts": [
        "Audiovisual arts", "Narrative arts",
    ],
    "Philosophy and religion": None,
    "Everyday life": None,
    "Society and social sciences": [
        "Social studies", "Politics and economics", "Culture",
    ],
    "Biology and health sciences": [
        "Animals", "Biology", "Health", "Plants",
    ],
    "Physical sciences": [
        "Basics and measurement", "Astronomy", "Chemistry",
        "Earth science", "Physics",
    ],
    "Technology": None,
    "Mathematics": None,
}


def _build_groups():
    """Build the full list of (list_page, config_name) tuples."""
    groups = [
        ("Wikipedia:Vital articles/Level 1", "level_1"),
        ("Wikipedia:Vital articles/Level 2", "level_2"),
        ("Wikipedia:Vital articles/Level 3", "level_3"),
    ]
    # Level 4: split by topic
    for topic in LEVEL_4_TOPICS:
        config = f"level_4_{topic.lower().replace(' ', '_').replace(',', '')}"
        groups.append((f"Wikipedia:Vital articles/Level 4/{topic}", config))
    # Level 5: some topics have sub-subpages
    for topic, subpages in LEVEL_5_TOPICS.items():
        if subpages is None:
            config = f"level_5_{topic.lower().replace(' ', '_').replace(',', '')}"
            groups.append((f"Wikipedia:Vital articles/Level 5/{topic}", config))
        else:
            for sub in subpages:
                config = f"level_5_{topic.lower().replace(' ', '_').replace(',', '')}_{sub.lower().replace(' ', '_').replace(',', '')}"
                groups.append((f"Wikipedia:Vital articles/Level 5/{topic}/{sub}", config))
    return groups


VITAL_ARTICLE_GROUPS = _build_groups()


def make_session() -> requests.Session:
    """Create a session with automatic retries and exponential backoff."""
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(
        total=3,
        backoff_factor=1,  # 1s, 2s, 4s
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# ─────────────────────────────────────────────
# STEP 1: FETCH TITLES FROM A SINGLE LIST PAGE
# ─────────────────────────────────────────────

def get_titles_for_group(session: requests.Session, list_page: str) -> list[str]:
    """Fetch all main-namespace article titles linked from a vital articles list page."""
    api = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "parse",
        "page": list_page,
        "prop": "links",
        "format": "json",
        "formatversion": 2,
    }
    r = session.get(api, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()

    if "parse" not in data:
        log.error(f"No parse result for {list_page}: {data.get('error')}")
        return []

    titles = []
    seen = set()
    for link in data["parse"]["links"]:
        if link.get("ns") == 0:
            title = link["title"]
            if title not in seen:
                seen.add(title)
                titles.append(title)

    log.info(f"  {list_page}: {len(titles)} titles")
    return titles


# ─────────────────────────────────────────────
# STEP 2: HTML PARSING
# ─────────────────────────────────────────────

def _normalize_text(text: str) -> str:
    """Clean up BeautifulSoup text extraction artifacts."""
    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)
    # Fix spaces before punctuation: " ." " ," " )" " ]" " :" " ;"
    text = re.sub(r" ([.,;:!?\)\]\}])", r"\1", text)
    # Fix spaces after opening brackets: "( " "[ "
    text = re.sub(r"([\(\[\{]) ", r"\1", text)
    # Fix citation brackets: "[ 22 ]" -> "[22]"
    text = re.sub(r"\[\s*(\d+)\s*\]", r"[\1]", text)
    return text.strip()


def _extract_links(element) -> Optional[list]:
    from bs4 import Tag
    links = []
    for a in element.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/wiki/"):
            href = "https://en.wikipedia.org" + href
        if href.startswith("#"):
            continue
        text = a.get_text(strip=True)
        if text:
            links.append({"url": href, "text": text})
    return links or None


def _parse_paragraph(p) -> Optional[dict]:
    text = _normalize_text(p.get_text(separator=" ", strip=True))
    if not text or len(text) < 10:
        return None
    return {"text": text, "links": _extract_links(p)}


def _parse_list_element(ul_or_ol) -> Optional[dict]:
    """Convert a <ul>/<ol> into a single paragraph-shaped part with bullet text."""
    lines = []
    all_links = []
    for li in ul_or_ol.find_all("li", recursive=False):
        text = _normalize_text(li.get_text(separator=" ", strip=True))
        if text:
            lines.append(f"• {text}")
            links = _extract_links(li)
            if links:
                all_links.extend(links)
    if not lines:
        return None
    part = {"text": "\n".join(lines), "links": all_links or None}
    return part


def _parse_infobox(table) -> Optional[dict]:
    name = None
    caption = table.find("caption")
    if caption:
        name = caption.get_text(strip=True)
    if not name and table.attrs:
        for cls in table.attrs.get("class", []):
            if cls not in ("infobox", ""):
                name = cls.replace("-", " ").title()
                break

    fields = []
    for row in table.find_all("tr"):
        th = row.find("th")
        td = row.find("td")
        if th and td:
            label = _normalize_text(th.get_text(separator=" ", strip=True))
            value = _normalize_text(td.get_text(separator=" ", strip=True))
            if label and value:
                fields.append({"name": label, "value": value})

    if not fields:
        return None
    return {"name": name or "Infobox", "fields": fields}


def parse_sections_from_html(html: str) -> tuple:
    from bs4 import BeautifulSoup, Tag

    soup = BeautifulSoup(html, "html.parser")

    # Extract infoboxes and remove from DOM
    infoboxes = []
    for table in soup.find_all("table", class_=re.compile(r"\binfobox\b")):
        parsed = _parse_infobox(table)
        if parsed:
            infoboxes.append(parsed)
        table.decompose()

    # Extract main image URL from first figure
    image_url = None
    for figure in soup.find_all("figure"):
        img = figure.find("img")
        if img:
            src = img.get("src", "")
            if src.startswith("//"):
                src = "https:" + src
            if src:
                image_url = src
            break

    # Walk Parsoid <section> elements to build sections list.
    body = soup.find("body") or soup

    def _collect_parts(container) -> list:
        parts = []
        for child in container.children:
            if not isinstance(child, Tag):
                continue
            if child.name == "p":
                part = _parse_paragraph(child)
                if part:
                    parts.append(part)
            elif child.name in ("ul", "ol"):
                part = _parse_list_element(child)
                if part:
                    parts.append(part)
        return parts

    def _process_section(section_el, default_name="Abstract") -> list:
        heading_el = section_el.find(re.compile(r"^h[2-4]$"), recursive=False)
        if heading_el:
            name = heading_el.get_text(strip=True)
            name = re.sub(r"\[edit\]|\s*\[.*?\]$", "", name).strip()
        else:
            name = default_name

        parts = _collect_parts(section_el)
        result = []
        if parts:
            result.append({"name": name, "parts": parts})

        for child_section in section_el.find_all("section", recursive=False):
            result.extend(_process_section(child_section, "Subsection"))

        return result

    all_sections = []
    for section_el in body.find_all("section", recursive=False):
        all_sections.extend(_process_section(section_el))

    # Drop the "Abstract" section — it duplicates the abstract column
    sections = [s for s in all_sections if s["name"] != "Abstract"]

    return sections, infoboxes, image_url


# ─────────────────────────────────────────────
# STEP 3: FETCH ONE ARTICLE
# ─────────────────────────────────────────────

def fetch_article(session: requests.Session, title: str) -> Optional[dict]:
    encoded = requests.utils.quote(title.replace(" ", "_"), safe="")

    # Summary endpoint
    r = session.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}",
        timeout=15,
    )
    if r.status_code == 404:
        return None
    r.raise_for_status()
    summary = r.json()

    if summary.get("type") == "disambiguation":
        return None

    # HTML endpoint — retry up to 3 times on any error (including connection errors
    # like ChunkedEncodingError which urllib3.Retry doesn't catch)
    html = None
    for attempt in range(3):
        try:
            r = session.get(
                f"https://en.wikipedia.org/api/rest_v1/page/html/{encoded}",
                timeout=45,
            )
            r.raise_for_status()
            html = r.text
            break
        except Exception as e:
            wait = 2 ** attempt
            log.warning(f"HTML attempt {attempt+1}/3 failed for '{title}': {e} — retrying in {wait}s")
            time.sleep(wait)
    if html is None:
        log.error(f"HTML permanently failed for '{title}', sections will be empty")
        html = ""

    sections, infoboxes, html_image_url = parse_sections_from_html(html)

    # Prefer summary's high-res image
    image_url = None
    image_width = None
    image_height = None
    if summary.get("originalimage"):
        img = summary["originalimage"]
        image_url = img.get("source")
        image_width = img.get("width")
        image_height = img.get("height")
    elif html_image_url:
        image_url = html_image_url

    return {
        "name": summary.get("title", title),
        "identifier": summary.get("pageid"),
        "url": (summary.get("content_urls") or {}).get("desktop", {}).get(
            "page", f"https://en.wikipedia.org/wiki/{encoded}"
        ),
        "date_modified": summary.get("timestamp"),
        "wikidata_id": summary.get("wikibase_item"),
        "description": summary.get("description"),
        "abstract": summary.get("extract"),
        "image_url": image_url,
        "image_width": image_width,
        "image_height": image_height,
        "sections": sections or None,
        "infoboxes": infoboxes or None,
    }


# ─────────────────────────────────────────────
# STEP 4: CHECKPOINT HELPERS
# ─────────────────────────────────────────────

def checkpoint_path_for(config_name: str) -> Path:
    return Path(f"checkpoint_{config_name}.json")

def articles_path_for(config_name: str) -> Path:
    return Path(f"articles_{config_name}.jsonl")

def load_checkpoint(config_name: str) -> set:
    p = checkpoint_path_for(config_name)
    if p.exists():
        with open(p) as f:
            return set(json.load(f))
    return set()

def save_checkpoint(config_name: str, done: set):
    with open(checkpoint_path_for(config_name), "w") as f:
        json.dump(list(done), f)

def load_articles(config_name: str) -> list[dict]:
    p = articles_path_for(config_name)
    if not p.exists():
        return []
    records = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


# ─────────────────────────────────────────────
# STEP 5: PROCESS ONE GROUP + PUSH TO HUB
# ─────────────────────────────────────────────

def process_group(
    session: requests.Session,
    list_page: str,
    config_name: str,
    repo_id: str,
) -> int:
    log.info(f"━━━ Starting group: {config_name} ({list_page}) ━━━")

    # 1. Get titles
    titles_cache = Path(f"titles_{config_name}.json")
    if titles_cache.exists():
        with open(titles_cache) as f:
            titles = json.load(f)
        log.info(f"  Loaded {len(titles)} cached titles for {config_name}")
    else:
        titles = get_titles_for_group(session, list_page)
        with open(titles_cache, "w") as f:
            json.dump(titles, f)

    if not titles:
        log.warning(f"  No titles found for {config_name}, skipping.")
        return 0

    # 2. Fetch articles with checkpointing
    done = load_checkpoint(config_name)
    remaining = [t for t in titles if t not in done]
    log.info(f"  {len(done)} already done, {len(remaining)} remaining")

    articles_file = articles_path_for(config_name)
    written = 0
    errors = 0

    with open(articles_file, "a", encoding="utf-8") as out:
        for i, title in enumerate(remaining):
            try:
                article = fetch_article(session, title)
                if article:
                    out.write(json.dumps(article, ensure_ascii=False) + "\n")
                    written += 1
            except Exception as e:
                log.error(f"  Error on '{title}': {e}")
                errors += 1

            done.add(title)

            if (i + 1) % 200 == 0:
                out.flush()
                save_checkpoint(config_name, done)
                log.info(f"  [{config_name}] {len(done)}/{len(titles)} | +{written} written | {errors} errors")

            time.sleep(0.35)

    save_checkpoint(config_name, done)

    # 3. Push to Hub
    all_articles = load_articles(config_name)
    log.info(f"  Total articles in {config_name}: {len(all_articles)}")

    if not all_articles:
        log.warning(f"  No articles to push for {config_name}")
        return 0

    push_to_hub(all_articles, config_name, repo_id)

    log.info(f"━━━ Completed {config_name}: {len(all_articles)} articles pushed ━━━\n")
    return len(all_articles)


# ─────────────────────────────────────────────
# STEP 6: PUSH TO HUGGINGFACE HUB
# ─────────────────────────────────────────────

def push_to_hub(articles: list[dict], config_name: str, repo_id: str):
    log.info(f"  Pushing {len(articles)} articles to Hub as config '{config_name}'...")

    ds = Dataset.from_list(articles)

    try:
        ds.push_to_hub(
            repo_id=repo_id,
            config_name=config_name,
            split="train",
            commit_message=f"Add {config_name}: {len(articles)} articles",
            private=False,
        )
        log.info(f"  ✓ Pushed config '{config_name}' to {repo_id}")
    except Exception as e:
        log.error(f"  ✗ Hub push failed for {config_name}: {e}")
        fallback = Path(f"fallback_{config_name}.parquet")
        ds.to_parquet(str(fallback))
        log.info(f"  Saved fallback to {fallback}")


# ─────────────────────────────────────────────
# STEP 7: MAIN ENTRY POINT
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build Wikipedia Vital Articles structured dataset")
    parser.add_argument("--repo", required=True, help="HuggingFace repo ID")
    parser.add_argument("--only", nargs="*", help="Only process specific config names")
    parser.add_argument("--skip-done", action="store_true", help="Skip fully checkpointed groups")
    args = parser.parse_args()

    session = make_session()

    total_articles = 0
    groups_done = 0
    groups_skipped = 0

    for list_page, config_name in VITAL_ARTICLE_GROUPS:

        if args.only and config_name not in args.only:
            groups_skipped += 1
            continue

        if args.skip_done:
            cp = checkpoint_path_for(config_name)
            titles_cache = Path(f"titles_{config_name}.json")
            if cp.exists() and titles_cache.exists():
                with open(titles_cache) as f:
                    cached_titles = json.load(f)
                with open(cp) as f:
                    done = set(json.load(f))
                if len(done) >= len(cached_titles) and len(cached_titles) > 0:
                    log.info(f"Skipping {config_name} (already complete: {len(done)} articles)")
                    groups_skipped += 1
                    continue

        n = process_group(session, list_page, config_name, args.repo)
        total_articles += n
        groups_done += 1
        time.sleep(2)

    log.info(f"\n{'='*60}")
    log.info(f"All done.")
    log.info(f"  Groups processed : {groups_done}")
    log.info(f"  Groups skipped   : {groups_skipped}")
    log.info(f"  Total articles   : {total_articles}")
    log.info(f"  HF Repo          : https://huggingface.co/datasets/{args.repo}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
