#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SERVICE=vietvoice
if [[ $EUID -eq 0 ]]; then SUDO=(); else SUDO=(sudo); fi
require_user() {
  if [[ $EUID -eq 0 ]]; then echo 'Run as your normal Ubuntu user; the script uses sudo when needed.' >&2; exit 1; fi
}
GENERATED_APP_PASSWORD=""
ensure_app_password() {
  if [[ ! -f .env ]]; then
    cp .env.example .env
    chmod 600 .env
  fi
  local cur_pass
  cur_pass="$(grep -E '^APP_PASSWORD=' .env | tail -n 1 | cut -d= -f2- | tr -d '\r' || true)"
  if [[ -z "$cur_pass" || "$cur_pass" == "change-me" ]]; then
    GENERATED_APP_PASSWORD="$(openssl rand -hex 20)"
    if grep -qE '^APP_PASSWORD=' .env; then
      sed -i "s/^APP_PASSWORD=.*/APP_PASSWORD=$GENERATED_APP_PASSWORD/" .env
    else
      printf '\nAPP_PASSWORD=%s\n' "$GENERATED_APP_PASSWORD" >> .env
    fi
    chmod 600 .env
  fi
}
