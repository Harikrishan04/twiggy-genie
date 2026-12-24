"""Load the dataset into Postgres. Safe to run again."""
import json
import os

import psycopg
from dotenv import load_dotenv


def insert(cur: psycopg.Cursor, table: str, rows: list[dict]) -> None:
    cols = list(rows[0])
    sql = (f"INSERT INTO {table} ({','.join(cols)}) "
           f"VALUES ({','.join(['%s'] * len(cols))}) ON CONFLICT (id) DO NOTHING")
    cur.executemany(sql, [[row[c] for c in cols] for row in rows])


def main() -> None:
    load_dotenv()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        for table in ("restaurants", "dishes"):  # restaurants first (foreign key)
            with open(f"data/{table}.json", encoding="utf-8") as f:
                insert(cur, table, json.load(f))


if __name__ == "__main__":
    main()
