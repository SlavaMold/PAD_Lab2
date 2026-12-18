# assistant

Independent API: `python -m uvicorn services.assistant.app:app --port 8106 --no-access-log`.

Configuration: `.env.example` beside this file (copy values to process environment; Docker Compose passes them automatically). Never use another service database credentials. Database URL, JWT secret and internal key are required. `MESSAGING_ENABLED=false` is supported only for isolated tests/local API development.

Endpoints: `/health`, `/ready`, `/docs`, `/openapi.json`. Public business routes and ownership rules: [API reference](../../docs/API.md).
