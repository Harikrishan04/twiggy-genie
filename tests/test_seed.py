import os

import psycopg
from dotenv import load_dotenv


def test_dataset_is_loaded() -> None:
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for table, expected in (("restaurants", 120), ("dishes", 3000)):
            count = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            assert count == expected
