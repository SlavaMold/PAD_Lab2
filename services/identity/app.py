import os
import re
from uuid import uuid4

from fastapi import Depends, HTTPException
from pydantic import Field, field_validator
from sqlalchemy import Column, String, select
from sqlalchemy.orm import declarative_base

from shared.contracts import Contract
from shared.runtime import Runtime, service_app
from shared.security import authenticated, issue_token, password_hash, password_matches

Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(String(36), primary_key=True)
    email = Column(String(254), unique=True, nullable=False)
    name = Column(String(100), nullable=False)
    password = Column(String(250), nullable=False)
    role = Column(String(10), nullable=False, default="user")


class Credentials(Contract):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=10, max_length=128)

    @field_validator("email")
    @classmethod
    def email_valid(cls, value):
        value = value.lower()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("email")
        return value


class Registration(Credentials):
    name: str = Field(min_length=1, max_length=100)


class Profile(Contract):
    name: str = Field(min_length=1, max_length=100)


def public(user):
    return {"id": user.id, "email": user.email, "name": user.name, "role": user.role}


def bootstrap_admin(runtime):
    email, password = os.environ["BOOTSTRAP_ADMIN_EMAIL"].lower(), os.environ["BOOTSTRAP_ADMIN_PASSWORD"]
    if len(password) < 12 or password.startswith("replace-"):
        raise ValueError("Configure a strong administrator password")
    with runtime.sessions.begin() as db:
        user = db.scalar(select(User).where(User.email == email))
        if user and user.role != "admin":
            raise ValueError("Bootstrap email belongs to a regular account")
        if not user:
            db.add(User(id=str(uuid4()), email=email, name="Администратор", role="admin", password=password_hash(password)))
            runtime.logger.info("Администратор | создан")


def create_app(database_url=None, messaging=None):
    runtime = Runtime("identity", Base.metadata, database_url, messaging)
    app = service_app(runtime)
    if os.environ.get("BOOTSTRAP_ON_START", "false").lower() == "true":
        runtime.startup_actions.append(lambda: bootstrap_admin(runtime))

    @app.post("/auth/register", status_code=201)
    def register(data: Registration):
        with runtime.sessions.begin() as db:
            if db.scalar(select(User).where(User.email == data.email)):
                raise HTTPException(409, "Адрес уже зарегистрирован")
            user = User(id=str(uuid4()), email=data.email, name=data.name, role="user", password=password_hash(data.password))
            db.add(user)
            db.flush()
            return public(user)

    @app.post("/auth/login")
    def login(data: Credentials):
        with runtime.sessions() as db:
            user = db.scalar(select(User).where(User.email == data.email))
            # Match an expensive dummy hash too, so unknown email isn't a cheap branch.
            encoded = user.password if user else password_hash("dummy-password-unused")
            if not password_matches(data.password, encoded) or user is None:
                raise HTTPException(401, "Неверный email или пароль")
            return {"access_token": issue_token(user), "token_type": "bearer", "expires_in": 3600, "user": public(user)}

    @app.get("/users/me")
    def me(actor=Depends(authenticated)):
        with runtime.sessions() as db:
            user = db.get(User, actor["sub"])
            if not user:
                raise HTTPException(401, "Пользователь не найден")
            return public(user)

    @app.patch("/users/me")
    def profile(data: Profile, actor=Depends(authenticated)):
        with runtime.sessions.begin() as db:
            user = db.get(User, actor["sub"])
            if not user:
                raise HTTPException(401, "Пользователь не найден")
            user.name = data.name
            return public(user)

    return app


app = create_app()
