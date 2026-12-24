import json
import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from dotenv import load_dotenv
from psycopg import sql
from psycopg.conninfo import make_conninfo

from scripts.seed import main as seed

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_is_loaded() -> None:
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for table, expected in (("restaurants", 120), ("dishes", 3000)):
            count = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            assert count == expected


@pytest.fixture
def seed_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Create and remove only a uniquely named test database, never the app DB."""
    load_dotenv()
    source_url = os.environ["DATABASE_URL"]
    database_name = f"twiggy_seed_test_{uuid4().hex}"
    test_url = make_conninfo(source_url, dbname=database_name)
    with psycopg.connect(source_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name)))
        try:
            with psycopg.connect(test_url) as conn:
                conn.execute((ROOT / "db/schema.sql").read_text(encoding="utf-8"))
            monkeypatch.setenv("DATABASE_URL", test_url)
            monkeypatch.chdir(ROOT)
            yield test_url
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(database_name)))


def read_dataset(database_url: str) -> dict[str, list[dict]]:
    with psycopg.connect(database_url) as conn:
        return {
            table: [row[0] for row in conn.execute(
                sql.SQL("SELECT to_jsonb(t) FROM {} AS t ORDER BY id").format(
                    sql.Identifier(table)
                )
            )]
            for table in ("restaurants", "dishes")
        }


def test_seed_preserves_dataset_and_reseeds_without_duplicates(seed_database: str) -> None:
    expected = {
        table: sorted(
            json.loads((ROOT / "data" / f"{table}.json").read_text(encoding="utf-8")),
            key=lambda row: row["id"],
        )
        for table in ("restaurants", "dishes")
    }
    for rows in expected.values():
        assert len(rows) == len({row["id"] for row in rows})

    seed()
    first_load = read_dataset(seed_database)
    assert first_load == expected

    seed()
    second_load = read_dataset(seed_database)
    assert second_load == first_load
    for table, rows in second_load.items():
        assert len(rows) == len(expected[table])
        assert len(rows) == len({row["id"] for row in rows})
