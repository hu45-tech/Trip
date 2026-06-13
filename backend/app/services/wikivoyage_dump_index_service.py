from __future__ import annotations

import gzip
import json
import bz2
import re
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from xml.etree.ElementTree import iterparse


WIKIVOYAGE_ROUTE_INDEX_SCHEMA_VERSION = 1
DEFAULT_WIKIVOYAGE_ROUTE_INDEX_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "wikivoyage_route_experience_cards.jsonl"
)


def load_wikivoyage_route_index_cards(index_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load normalized route experience cards from a local Wikivoyage light index."""

    path = Path(index_path) if index_path else DEFAULT_WIKIVOYAGE_ROUTE_INDEX_PATH
    if not path.exists():
        return []

    stat = path.stat()
    return [
        dict(card)
        for card in _load_wikivoyage_route_index_cards_cached(
            str(path.resolve()),
            stat.st_mtime_ns,
            stat.st_size,
        )
    ]


def read_wikivoyage_title_dump(titles_path: str | Path) -> set[str]:
    """Read Wikivoyage all-titles style dumps into normalized page titles."""

    titles: set[str] = set()
    for raw_line in _iter_text_lines(titles_path):
        title = _normalize_dump_title(raw_line)
        if title:
            titles.add(title)
    return titles


def read_wikivoyage_page_sql_dump(page_sql_path: str | Path) -> dict[str, str]:
    """Read page.sql dump rows into page_id -> normalized title for namespace 0 pages."""

    page_titles: dict[str, str] = {}
    for row in _iter_sql_insert_rows(page_sql_path):
        if len(row) < 3 or row[1] != "0":
            continue
        page_id = row[0]
        title = _normalize_dump_title(row[2])
        if page_id and title:
            page_titles[page_id] = title
    return page_titles


def read_wikivoyage_redirect_sql_dump(
    redirect_sql_path: str | Path,
    page_titles_by_id: dict[str, str],
) -> dict[str, set[str]]:
    """Read redirect.sql dump rows into target title -> redirect alias titles."""

    redirects_by_target: dict[str, set[str]] = {}
    for row in _iter_sql_insert_rows(redirect_sql_path):
        if len(row) < 3 or row[1] != "0":
            continue
        source_title = page_titles_by_id.get(row[0])
        target_title = _normalize_dump_title(row[2])
        if source_title and target_title:
            redirects_by_target.setdefault(target_title, set()).add(source_title)
    return redirects_by_target


def read_wikivoyage_articles_dump_titles(articles_path: str | Path) -> set[str]:
    """Stream pages-articles XML dumps and return namespace 0 page titles."""

    titles: set[str] = set()
    title_text = ""
    namespace_text = ""
    in_page = False

    with _open_xml_dump(articles_path) as handle:
        for event, element in iterparse(handle, events=("start", "end")):
            tag = _local_xml_tag(element.tag)
            if event == "start" and tag == "page":
                in_page = True
                title_text = ""
                namespace_text = ""
            elif event == "end" and in_page and tag == "title":
                title_text = element.text or ""
            elif event == "end" and in_page and tag == "ns":
                namespace_text = element.text or ""
            elif event == "end" and tag == "page":
                if namespace_text == "0":
                    title = _normalize_dump_title(title_text)
                    if title:
                        titles.add(title)
                in_page = False
                element.clear()
            elif event == "end":
                element.clear()

    return titles


def build_wikivoyage_route_index_cards(
    seed_cards: Iterable[dict[str, Any]],
    *,
    titles_path: str | Path | None = None,
    articles_path: str | Path | None = None,
    page_sql_path: str | Path | None = None,
    redirect_sql_path: str | Path | None = None,
    categorylinks_path: str | Path | None = None,
    pagelinks_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Build an offline light index from local Wikivoyage dump metadata and curated seeds.

    v1 uses dump titles/page metadata as coverage validation and keeps optional
    dump paths as source metadata. It does not fetch pages online and does not
    infer unsupported route claims from raw titles alone.
    """

    title_index = read_wikivoyage_title_dump(titles_path) if titles_path else set()
    page_titles_by_id = read_wikivoyage_page_sql_dump(page_sql_path) if page_sql_path else {}
    page_sql_title_index = set(page_titles_by_id.values())
    article_title_index = read_wikivoyage_articles_dump_titles(articles_path) if articles_path else set()
    redirect_aliases_by_target = (
        read_wikivoyage_redirect_sql_dump(redirect_sql_path, page_titles_by_id)
        if redirect_sql_path and page_titles_by_id
        else {}
    )
    combined_title_index = title_index | page_sql_title_index | article_title_index
    dump_files = _dump_file_manifest(
        titles_path=titles_path,
        articles_path=articles_path,
        page_sql_path=page_sql_path,
        redirect_sql_path=redirect_sql_path,
        categorylinks_path=categorylinks_path,
        pagelinks_path=pagelinks_path,
    )
    indexed_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    cards: list[dict[str, Any]] = []

    for seed_card in seed_cards:
        candidate_titles = _candidate_titles_for_card(seed_card)
        expanded_candidate_titles = set(candidate_titles)
        for title in candidate_titles:
            expanded_candidate_titles.update(redirect_aliases_by_target.get(title, set()))

        matched_titles = sorted(combined_title_index & expanded_candidate_titles) if combined_title_index else []
        matched_redirects = sorted(set().union(*(redirect_aliases_by_target.get(title, set()) for title in candidate_titles)))
        if combined_title_index and not matched_titles:
            continue

        card = _normalize_route_index_card(
            seed_card,
            indexed_at=indexed_at,
            dump_files=dump_files,
            matched_titles=matched_titles,
            matched_redirects=matched_redirects,
            title_index_used=bool(combined_title_index),
        )
        cards.append(card)

    cards.sort(key=lambda card: str(card.get("card_id") or ""))
    return cards


def write_wikivoyage_route_index_cards(cards: Iterable[dict[str, Any]], output_path: str | Path) -> int:
    """Write route index cards as JSONL and return the number of cards written."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for card in cards:
            handle.write(json.dumps(card, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    return count


@lru_cache(maxsize=16)
def _load_wikivoyage_route_index_cards_cached(
    path: str,
    mtime_ns: int,
    size: int,
) -> tuple[dict[str, Any], ...]:
    del mtime_ns, size
    cards: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw_card = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid Wikivoyage route index JSONL at line {line_number}: {exc}") from exc
            if isinstance(raw_card, dict):
                cards.append(_normalize_route_index_card(raw_card))
    return tuple(cards)


def _normalize_route_index_card(
    raw_card: dict[str, Any],
    *,
    indexed_at: str | None = None,
    dump_files: dict[str, str] | None = None,
    matched_titles: list[str] | None = None,
    matched_redirects: list[str] | None = None,
    title_index_used: bool | None = None,
) -> dict[str, Any]:
    card = dict(raw_card)
    card.setdefault("schema_version", WIKIVOYAGE_ROUTE_INDEX_SCHEMA_VERSION)
    card.setdefault("source", "wikivoyage")
    card.setdefault("source_access", "offline_dump_light_index")
    card.setdefault("source_quality", "wikivoyage_offline_light_index")
    card.setdefault("support_count", 1)
    card.setdefault("confidence", 0.74)
    if dump_files is not None:
        card["dump_files"] = dump_files
    if indexed_at is not None:
        card["indexed_at"] = indexed_at
    if matched_titles is not None:
        card["dump_titles"] = matched_titles
    if matched_redirects:
        card["dump_redirects"] = matched_redirects
        aliases = [str(item) for item in (card.get("city_aliases") or [])]
        card["city_aliases"] = _dedupe_texts([*aliases, *matched_redirects])
    if title_index_used is not None:
        card["dump_signals"] = {
            "title_index_used": title_index_used,
            "title_match": bool(matched_titles),
            "redirect_match": bool(matched_redirects),
            "articles_manifested": bool((dump_files or {}).get("articles")),
            "page_sql_manifested": bool((dump_files or {}).get("page_sql")),
            "redirect_sql_manifested": bool((dump_files or {}).get("redirect_sql")),
            "categorylinks_manifested": bool((dump_files or {}).get("categorylinks")),
            "pagelinks_manifested": bool((dump_files or {}).get("pagelinks")),
        }
    return card


def _candidate_titles_for_card(card: dict[str, Any]) -> set[str]:
    titles: set[str] = set()
    for alias in card.get("city_aliases") or []:
        title = _normalize_dump_title(alias)
        if title:
            titles.add(title)

    source_url = str(card.get("source_url") or "")
    if "/wiki/" in source_url:
        titles.add(_normalize_dump_title(source_url.rsplit("/wiki/", 1)[-1]))

    city = _normalize_dump_title(card.get("city"))
    if city:
        titles.add(city)
    return titles


def _dump_file_manifest(
    *,
    titles_path: str | Path | None,
    articles_path: str | Path | None,
    page_sql_path: str | Path | None,
    redirect_sql_path: str | Path | None,
    categorylinks_path: str | Path | None,
    pagelinks_path: str | Path | None,
) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for key, value in {
        "titles": titles_path,
        "articles": articles_path,
        "page_sql": page_sql_path,
        "redirect_sql": redirect_sql_path,
        "categorylinks": categorylinks_path,
        "pagelinks": pagelinks_path,
    }.items():
        if value:
            manifest[key] = str(Path(value))
    return manifest


def _iter_text_lines(path: str | Path) -> Iterable[str]:
    source = Path(path)
    if source.suffix == ".gz":
        with gzip.open(source, "rt", encoding="utf-8", errors="replace") as handle:
            yield from handle
        return
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        yield from handle


def _iter_sql_insert_rows(path: str | Path) -> Iterable[list[str]]:
    for line in _iter_text_lines(path):
        if not line.startswith("INSERT INTO"):
            continue
        values = line.partition(" VALUES ")[2].strip()
        if values.endswith(";"):
            values = values[:-1]
        yield from _parse_sql_value_rows(values)


def _parse_sql_value_rows(values: str) -> Iterable[list[str]]:
    row: list[str] = []
    token: list[str] = []
    in_string = False
    escape = False
    in_row = False

    for char in values:
        if escape:
            token.append(char)
            escape = False
            continue
        if in_string and char == "\\":
            escape = True
            continue
        if char == "'":
            in_string = not in_string
            continue
        if not in_string and char == "(":
            in_row = True
            row = []
            token = []
            continue
        if not in_string and in_row and char == ",":
            row.append(_clean_sql_token("".join(token)))
            token = []
            continue
        if not in_string and in_row and char == ")":
            row.append(_clean_sql_token("".join(token)))
            yield row
            in_row = False
            row = []
            token = []
            continue
        if in_row:
            token.append(char)


def _clean_sql_token(value: str) -> str:
    if value == "NULL":
        return ""
    return re.sub(r"\\(.)", r"\1", value.strip())


def _open_xml_dump(path: str | Path):
    source = Path(path)
    if source.suffix == ".bz2":
        return bz2.open(source, "rb")
    if source.suffix == ".gz":
        return gzip.open(source, "rb")
    return source.open("rb")


def _local_xml_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _normalize_dump_title(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if "\t" in text:
        text = text.split("\t")[-1]
    text = text.rsplit("/", 1)[-1] if text.startswith("https://") else text
    text = text.replace("_", " ").strip()
    return text.lower()


def _dedupe_texts(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result
