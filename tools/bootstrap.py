"""Run inside identity container; explicit admin creation, never public role assignment."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import select
from services.identity.app import Base, User, app
from shared.security import password_hash
from uuid import uuid4


def main():
    rt = app.state.runtime
    Base.metadata.create_all(rt.engine)
    email, password = os.environ["BOOTSTRAP_ADMIN_EMAIL"].lower(), os.environ["BOOTSTRAP_ADMIN_PASSWORD"]
    if len(password) < 12 or password.startswith("replace-"):
        raise ValueError("Configure a strong BOOTSTRAP_ADMIN_PASSWORD")
    with rt.sessions.begin() as db:
        user = db.scalar(select(User).where(User.email == email))
        if user:
            if user.role != "admin":
                raise ValueError("Email belongs to a regular account; choose another admin email")
            print("Administrator already exists; password preserved.")
        else:
            db.add(User(id=str(uuid4()), email=email, name="Администратор", role="admin", password=password_hash(password)))
            print("Administrator created. Credentials remain in .env.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
