#!/usr/bin/env sh
set -eu

env_file="$(dirname "$0")/../.env.langfuse"

if [ -e "$env_file" ]; then
  echo "$env_file exists, keeping its secrets"
  exit 0
fi

umask 077
cat > "$env_file" <<EOF
LANGFUSE_POSTGRES_PASSWORD=$(openssl rand -hex 24)
LANGFUSE_CLICKHOUSE_PASSWORD=$(openssl rand -hex 24)
LANGFUSE_REDIS_PASSWORD=$(openssl rand -hex 24)
LANGFUSE_MINIO_PASSWORD=$(openssl rand -hex 24)
LANGFUSE_SALT=$(openssl rand -hex 32)
LANGFUSE_ENCRYPTION_KEY=$(openssl rand -hex 32)
LANGFUSE_NEXTAUTH_SECRET=$(openssl rand -hex 32)
EOF
echo "Wrote $env_file"
