"""Run inside identity container; proves own DB access and denial of another DB."""
import json
import os
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError


def main():
    url = make_url(os.environ["DATABASE_URL"])
    with create_engine(url).connect() as db:
        assert db.execute(text("SELECT current_user")).scalar_one() == "identity"
    denied = False
    try:
        with create_engine(url.set(database="recipes")).connect() as db:
            db.execute(text("SELECT 1"))
    except OperationalError:
        denied = True
    if not denied:
        raise AssertionError("Identity unexpectedly connected to Recipes database")
    report = {"kind": "real_postgresql_permissions", "own_database": True, "foreign_database_denied": True, "errors": 0}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
