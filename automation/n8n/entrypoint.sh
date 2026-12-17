#!/bin/sh
# Start n8n for PredMaint:
#   1. derive the owner's bcrypt hash from N8N_OWNER_PASSWORD (the owner is
#      managed by environment variables: no first-visit sign-up to race for),
#   2. import the SMTP credential and the workflows from the repository and
#      publish them (when N8N_IMPORT_WORKFLOWS_ON_START is true),
#   3. hand over to the image's own entrypoint.
set -eu

: "${N8N_ENCRYPTION_KEY:?N8N_ENCRYPTION_KEY must be set}"
: "${N8N_OWNER_EMAIL:?N8N_OWNER_EMAIL must be set}"
: "${N8N_OWNER_PASSWORD:?N8N_OWNER_PASSWORD must be set}"
: "${PREDMAINT_AUTOMATION_API_KEY:?AUTOMATION_API_KEY must be set in .env}"
: "${PREDMAINT_WEBHOOK_SECRET:?AUTOMATION_WEBHOOK_SECRET must be set in .env}"
# Checked here rather than in docker-compose.yml: compose interpolates every
# service, so a required variable there would also block `up postgres`.
for secret in "$PREDMAINT_AUTOMATION_API_KEY" "$PREDMAINT_WEBHOOK_SECRET"; do
  if [ "${#secret}" -lt 32 ]; then
    echo "AUTOMATION_API_KEY and AUTOMATION_WEBHOOK_SECRET must be at least 32 characters" >&2
    exit 1
  fi
done

N8N_ROOT=/usr/local/lib/node_modules/n8n
WORKFLOWS=/automation/n8n/workflows

if [ "${#N8N_OWNER_PASSWORD}" -lt 12 ]; then
  echo "N8N_OWNER_PASSWORD must be at least 12 characters" >&2
  exit 1
fi
N8N_INSTANCE_OWNER_PASSWORD_HASH=$(node -e '
  const bcrypt = require(process.argv[1] + "/node_modules/bcryptjs");
  process.stdout.write(bcrypt.hashSync(process.env.N8N_OWNER_PASSWORD, 10));
' "$N8N_ROOT")
export N8N_INSTANCE_OWNER_MANAGED_BY_ENV=true
export N8N_INSTANCE_OWNER_EMAIL="$N8N_OWNER_EMAIL"
export N8N_INSTANCE_OWNER_FIRST_NAME="${N8N_OWNER_FIRST_NAME:-PredMaint}"
export N8N_INSTANCE_OWNER_LAST_NAME="${N8N_OWNER_LAST_NAME:-Admin}"
export N8N_INSTANCE_OWNER_PASSWORD_HASH
unset N8N_OWNER_PASSWORD

if [ "${N8N_IMPORT_WORKFLOWS_ON_START:-true}" = "true" ]; then
  # The SMTP credential is built from the environment and encrypted by n8n on
  # import; the plaintext file lives in a private temporary directory only.
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  node -e '
    const e = process.env;
    const cred = [{
      id: "pmSmtpCredential",
      name: "PredMaint SMTP",
      type: "smtp",
      data: {
        user: e.SMTP_USER || "",
        password: e.SMTP_PASSWORD || "",
        host: e.SMTP_HOST || "localhost",
        port: Number(e.SMTP_PORT || 25),
        secure: (e.SMTP_SECURE || "false") === "true",
        disableStartTls: false,
      },
    }];
    require("fs").writeFileSync(process.argv[1], JSON.stringify(cred), { mode: 0o600 });
  ' "$tmp/credentials.json"
  n8n import:credentials --input="$tmp/credentials.json"
  rm -rf "$tmp"
  trap - EXIT

  n8n import:workflow --separate --input="$WORKFLOWS"
  for file in "$WORKFLOWS"/*.json; do
    id=$(node -e 'const w = require(process.argv[1]); if (w.active) process.stdout.write(w.id);' "$file")
    if [ -n "$id" ]; then
      n8n publish:workflow --id="$id"
    fi
  done
fi

exec tini -- /docker-entrypoint.sh "$@"
