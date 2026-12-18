"""Initialize secrets without overwriting an existing .env or printing credentials."""
import secrets
from pathlib import Path


def main():
    path = Path(__file__).resolve().parents[1] / ".env"
    fields = {"JWT_SECRET": secrets.token_urlsafe(48), "INTERNAL_SERVICE_KEY": secrets.token_urlsafe(48),
              "POSTGRES_PASSWORD": secrets.token_hex(24), "RABBITMQ_PASSWORD": secrets.token_hex(24),
              "BOOTSTRAP_ADMIN_EMAIL": "admin@example.local", "BOOTSTRAP_ADMIN_PASSWORD": secrets.token_urlsafe(24),
              "GATEWAY_PORT": "8088", "LANGFUSE_ENABLED": "false", "LANGFUSE_BASE_URL": "https://cloud.langfuse.com",
              "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": "", "LANGFUSE_CAPTURE_CONTENT": "false"}
    for service in ("identity", "recipes", "collections", "planning", "shopping", "assistant"):
        fields[service.upper() + "_DB_PASSWORD"] = secrets.token_hex(24)
    existing = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    keys = {line.split("=", 1)[0].strip() for line in existing.splitlines() if "=" in line and not line.lstrip().startswith("#")}
    additions = {key: value for key, value in fields.items() if key not in keys}
    with path.open("a", encoding="utf-8") as stream:
        if existing and not existing.endswith("\n"):
            stream.write("\n")
        stream.write("\n".join(f"{key}={value}" for key, value in additions.items()) + ("\n" if additions else ""))
    print(f".env: added {len(additions)} settings; existing values preserved. Administrator credentials stay in this file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
