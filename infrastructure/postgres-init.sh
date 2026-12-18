#!/bin/sh
set -eu
for service in identity recipes collections planning shopping assistant; do
  upper=$(printf '%s' "$service" | tr '[:lower:]' '[:upper:]')
  eval "role_password=\${${upper}_DB_PASSWORD}"
  # All role passwords differ. psql variables quote credentials as SQL literals.
  psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
    -v role_name="$service" -v role_password="$role_password" <<'SQL'
CREATE ROLE :"role_name" LOGIN PASSWORD :'role_password';
CREATE DATABASE :"role_name" OWNER :"role_name";
REVOKE CONNECT ON DATABASE :"role_name" FROM PUBLIC;
GRANT CONNECT ON DATABASE :"role_name" TO :"role_name";
SQL
done
