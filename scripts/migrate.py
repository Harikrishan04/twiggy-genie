"""Apply idempotent schema migrations to an existing or fresh database."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

MIGRATION = Path(__file__).resolve().parents[1] / "db/migrations/003_user_address.sql"
ALLERGEN_CONSTRAINTS = (
    ("users", "users_allergens_check"),
    ("dishes", "dishes_allergens_check"),
)
ALLOWED_ALLERGENS_SQL = (
    "ARRAY['dairy','egg','gluten','peanut','shellfish','soy','tree_nut']::text[]"
)


def _add_allergen_constraints(conn: psycopg.Connection) -> None:
    for table, constraint in ALLERGEN_CONSTRAINTS:
        conn.execute(
            f"""DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = '{constraint}'
          AND conrelid = '{table}'::regclass
          AND contype = 'c'
    ) THEN
        ALTER TABLE {table}
            ADD CONSTRAINT {constraint}
            CHECK (allergens <@ {ALLOWED_ALLERGENS_SQL});
    END IF;
END $$;"""
        )


def main() -> None:
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(MIGRATION.read_text(encoding="utf-8"))
        _add_allergen_constraints(conn)


if __name__ == "__main__":
    main()
