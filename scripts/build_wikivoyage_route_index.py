from __future__ import annotations

import argparse
import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.route_experience_sources import WIKIVOYAGE_ROUTE_EXPERIENCE_SEEDS  # noqa: E402
from app.services.wikivoyage_dump_index_service import (  # noqa: E402
    DEFAULT_WIKIVOYAGE_ROUTE_INDEX_PATH,
    build_wikivoyage_route_index_cards,
    write_wikivoyage_route_index_cards,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a local Wikivoyage route experience light index from dump metadata. "
            "The script reads local files only; it never downloads pages during planning."
        )
    )
    parser.add_argument(
        "--titles",
        type=Path,
        default=None,
        help="Path to zhwikivoyage-latest-all-titles-in-ns0.gz or a plain title list.",
    )
    parser.add_argument(
        "--articles",
        type=Path,
        default=None,
        help="Optional path to zhwikivoyage-latest-pages-articles.xml.bz2 for page-title coverage.",
    )
    parser.add_argument(
        "--page-sql",
        type=Path,
        default=None,
        help="Optional path to zhwikivoyage-latest-page.sql.gz for page title/id coverage.",
    )
    parser.add_argument(
        "--redirect-sql",
        type=Path,
        default=None,
        help="Optional path to zhwikivoyage-latest-redirect.sql.gz for redirect aliases.",
    )
    parser.add_argument(
        "--categorylinks",
        type=Path,
        default=None,
        help="Optional path to zhwikivoyage-latest-categorylinks.sql.gz for provenance metadata.",
    )
    parser.add_argument(
        "--pagelinks",
        type=Path,
        default=None,
        help="Optional path to zhwikivoyage-latest-pagelinks.sql.gz for provenance metadata.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_WIKIVOYAGE_ROUTE_INDEX_PATH,
        help="Output JSONL path consumed by WikivoyageSeedRouteExperienceProvider.",
    )
    args = parser.parse_args()
    if not any([args.titles, args.articles, args.page_sql]):
        parser.error("At least one of --titles, --articles, or --page-sql is required.")

    cards = build_wikivoyage_route_index_cards(
        WIKIVOYAGE_ROUTE_EXPERIENCE_SEEDS,
        titles_path=args.titles,
        articles_path=args.articles,
        page_sql_path=args.page_sql,
        redirect_sql_path=args.redirect_sql,
        categorylinks_path=args.categorylinks,
        pagelinks_path=args.pagelinks,
    )
    count = write_wikivoyage_route_index_cards(cards, args.output)
    print(f"wrote {count} Wikivoyage route experience cards to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
