"""Apply the T03 address migration to an existing or fresh database."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

MIGRATION = Path(__file__).resolve().parents[1] / "db/migrations/003_user_address.sql"


def main() -> None:
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(MIGRATION.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
