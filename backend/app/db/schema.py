"""Runtime database schema checks for local development."""

from __future__ import annotations

from sqlalchemy import text

from .models import Base
from .session import engine

MEMORY_EMBEDDING_DIMENSIONS = 1024


def ensure_runtime_schema() -> None:
    """Create missing tables and patch small backward-compatible schema gaps."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=conn)
        _patch_memory_embedding_dimension(conn)
        conn.execute(
            text(
                """
                ALTER TABLE memory_items
                ADD COLUMN IF NOT EXISTS source_trip_plan_id UUID NULL
                """
            )
        )
        conn.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1
                        FROM pg_constraint
                        WHERE conname = 'fk_memory_items_source_trip_plan_id'
                    ) THEN
                        ALTER TABLE memory_items
                        ADD CONSTRAINT fk_memory_items_source_trip_plan_id
                        FOREIGN KEY (source_trip_plan_id)
                        REFERENCES trip_plans(id)
                        ON DELETE SET NULL;
                    END IF;
                END $$;
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_items_source_trip_plan_id
                ON memory_items (source_trip_plan_id)
                """
            )
        )


def _patch_memory_embedding_dimension(conn) -> None:
    type_name = conn.execute(
        text(
            """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            WHERE a.attrelid = 'memory_embeddings'::regclass
              AND a.attname = 'embedding'
              AND NOT a.attisdropped
            """
        )
    ).scalar()
    expected_type = f"vector({MEMORY_EMBEDDING_DIMENSIONS})"
    if not type_name or str(type_name).lower() == expected_type:
        return

    print(
        "[DB] memory_embeddings.embedding is "
        f"{type_name}; clearing derived embeddings and migrating to {expected_type}."
    )
    conn.execute(text("DELETE FROM memory_embeddings"))
    conn.execute(
        text(
            f"""
            ALTER TABLE memory_embeddings
            ALTER COLUMN embedding TYPE vector({MEMORY_EMBEDDING_DIMENSIONS})
            """
        )
    )
