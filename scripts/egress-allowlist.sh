#!/usr/bin/env bash
# Egress allowlist wrapper for Hermes container.
# Runs as entrypoint, configures iptables to restrict outbound traffic,
# then execs the original command.
#
# Usage: egress-allowlist.sh <provider> <model> -- <original-command...>
# Provider: nvidia

log() { echo "[egress-allowlist] $*" >&2; }

# --- Testable seams -------------------------------------------------------
# The functions below are the whole egress decision (base-URL parsing,
# base-URL host resolution, iptables emission). Tests source this script
# (see the guard after these definitions), stub resolve_domain/iptables,
# and call them without root or a real netfilter. Executed as the
# container entrypoint the behaviour below the guard is unchanged.

# Resolve domain to IPs (IPv4 only for simplicity)
resolve_domain() {
    local domain="$1"
    getent ahostsv4 "$domain" 2>/dev/null | awk '{print $1}' | sort -u || true
}

# Print "<host> <default-or-explicit port>" for an http(s) base URL.
# The path (e.g. /v1) never leaks into host:port. Port defaults to
# 443 for https and 80 for http when the URL has no explicit port.
egress_parse_base_url() {
    local url="$1"
    local scheme="${url%%://*}"
    local rest="${url#*://}"
    local hostport="${rest%%/*}"
    local host="" port=""
    if [[ "$hostport" =~ ^(\[[^]]*\])(:([0-9]+))?$ ]]; then
        host="${BASH_REMATCH[1]}"
        port="${BASH_REMATCH[3]:-}"
    else
        host="${hostport%%:*}"
        if [[ "$hostport" == *:* ]]; then
            port="${hostport##*:}"
        fi
    fi
    if [[ -z "$port" ]]; then
        if [[ "$scheme" == "https" ]]; then port=443; else port=80; fi
    fi
    printf '%s %s\n' "$host" "$port"
}

egress_is_loopback_host() {
    case "$1" in
        localhost|127.0.0.1|::1|"[::1]") return 0 ;;
        *) return 1 ;;
    esac
}

# FreeLLMAPI / custom OpenAI-compatible endpoint: allow exactly its host:port.
# (localhost/127.0.0.1 внутри контейнера — это сам контейнер; роутер на хосте
# доступен как host.docker.internal — см. --add-host в docker_command.)
# Sets the globals BASE_URL_IPS / BASE_URL_PORT. Loopback hosts and
# unresolvable hosts add nothing (fail closed: no allow rule is emitted).
egress_collect_base_url() {
    BASE_URL_IPS=()
    BASE_URL_PORT=""
    if [[ -z "${HERMES_BASE_URL:-}" ]]; then
        return 0
    fi
    local bu_host="" bu_port=""
    read -r bu_host bu_port <<< "$(egress_parse_base_url "$HERMES_BASE_URL")"
    if egress_is_loopback_host "$bu_host"; then
        # Не логируем полный HERMES_BASE_URL: в нём могут быть путь/креды.
        log "HERMES_BASE_URL host $bu_host:$bu_port указывает на loopback; из контейнера хост доступен как host.docker.internal"
        return 0
    fi
    local bu_ips="" ip=""
    bu_ips=$(resolve_domain "$bu_host")
    if [[ -z "$bu_ips" ]]; then
        log "WARNING: could not resolve HERMES_BASE_URL host $bu_host"
        return 0
    fi
    while IFS= read -r ip; do
        [[ -n "$ip" ]] && BASE_URL_IPS+=("$ip")
    done <<< "$bu_ips"
    BASE_URL_PORT="$bu_port"
    log "Allowing HERMES_BASE_URL $bu_host:$bu_port -> ${BASE_URL_IPS[*]}"
}

# Emit the OUTPUT ruleset from ALLOWED_IPS / BASE_URL_IPS / BASE_URL_PORT.
egress_apply_iptables() {
    local ip=""
    # Setup iptables
    log "Configuring iptables..."

    # Flush existing rules (container starts fresh)
    iptables -F OUTPUT 2>/dev/null || true
    iptables -X 2>/dev/null || true

    # Default policy: DROP
    iptables -P OUTPUT DROP

    # Allow loopback
    iptables -A OUTPUT -o lo -j ACCEPT

    # Allow established/related connections
    iptables -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT

    # Allow DNS (UDP 53) - needed for resolution inside container
    iptables -A OUTPUT -p udp --dport 53 -j ACCEPT
    iptables -A OUTPUT -p tcp --dport 53 -j ACCEPT

    # Allow specific IPs (HTTPS only)
    for ip in "${ALLOWED_IPS[@]}"; do
        iptables -A OUTPUT -d "$ip" -p tcp --dport 443 -j ACCEPT
        # Also allow HTTP for some registries
        iptables -A OUTPUT -d "$ip" -p tcp --dport 80 -j ACCEPT
    done

    # Allow FreeLLMAPI/custom endpoint exactly at its port (может быть :3001 и т.п.)
    for ip in "${BASE_URL_IPS[@]+"${BASE_URL_IPS[@]}"}"; do
        iptables -A OUTPUT -d "$ip" -p tcp --dport "$BASE_URL_PORT" -j ACCEPT
    done

    # Log dropped packets (for debugging); non-fatal if the kernel lacks xt_LOG.
    iptables -A OUTPUT -j LOG --log-prefix "[EGRESS-DROP] " --log-level 4 2>/dev/null || true

    # IPv6 не должен обходить OUTPUT DROP: если демен включил IPv6, политика
    # iptables не распространяется на ip6tables.
    if command -v ip6tables >/dev/null 2>&1; then
      # Ошибка ip6tables не должна молча оставлять IPv6 открытым: только
      # подтверждённые DROP-политика/правила, иначе fail-closed.
      if ! ip6tables -F OUTPUT; then
        log "ERROR: ip6tables -F OUTPUT failed; refusing to start with unrestricted IPv6"
        return 1
      fi
      if ! ip6tables -P OUTPUT DROP; then
        log "ERROR: ip6tables -P OUTPUT DROP failed; refusing to start with unrestricted IPv6"
        return 1
      fi
      if ! ip6tables -A OUTPUT -o lo -j ACCEPT; then
        log "ERROR: ip6tables loopback rule failed; refusing to start"
        return 1
      fi
      if ! ip6tables -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT; then
        log "ERROR: ip6tables conntrack rule failed; refusing to start"
        return 1
      fi
      log "IPv6 OUTPUT default DROP configured"
    else
      log "WARNING: ip6tables missing, IPv6 egress is not restricted"
    fi
}

# Sourced (tests): only the functions above are defined, no entrypoint logic.
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    return 0 2>/dev/null || exit 0
fi

set -euo pipefail

PROVIDER="${1:-}"
MODEL="${2:-}"
shift 2

if [[ "$1" != "--" ]]; then
    echo "Usage: $0 <provider> <model> -- <command...>" >&2
    exit 1
fi
shift

ORIGINAL_CMD=("$@")

# The pinned Hermes image does not ship iptables, and this wrapper replaces the
# image entrypoint, so install the tool while egress is still open.
# Вывод apt уходит в stderr: stdout принадлежит Hermes, и мусор установки
# не должен попадать в stdout агента (иначе в transcript/answer едет шум).
if ! command -v iptables >/dev/null 2>&1; then
    log "Installing iptables (missing from the pinned Hermes image)..."
    apt-get update -qq >&2
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends iptables >&2
fi

# /init is bypassed by --entrypoint, so run the image's stage2 hook directly
# (exactly like entrypoint-dispatch.sh does for non-PID-1 runtimes). Otherwise
# HERMES_UID/HERMES_GID are not applied and Hermes cannot write to /workspace.
# Вывод stage2 уходит в stderr: stdout принадлежит Hermes, иначе в stdout
# агента попадает шум установки («Changing hermes UID», «Syncing bundled
# skills») и финальный ответ модели тонет в нём.
export PATH="/command:/package/admin/s6/command:${PATH}"
/opt/hermes/docker/stage2-hook.sh >&2

# Allowed domains per provider (resolved to IPs at runtime)
declare -A ALLOWED_DOMAINS=(
    ["nvidia"]="integrate.api.nvidia.com"
)

# Additional always-allowed domains
ALWAYS_ALLOWED=(
    "models.dev"             # Hermes resolves provider metadata at startup
    "registry.npmjs.org"     # for npm if needed
    "pypi.org"               # for pip if needed
    "files.pythonhosted.org"
    "raw.githubusercontent.com"  # легальные ассеты с лицензией (allow-assets)
    "upload.wikimedia.org"
    "images.unsplash.com"
)

# Build allowed IP list
ALLOWED_IPS=()
DOMAINS=()

# Add provider-specific domain
if [[ -n "${ALLOWED_DOMAINS[$PROVIDER]:-}" ]]; then
    DOMAINS+=("${ALLOWED_DOMAINS[$PROVIDER]}")
fi

# FreeLLMAPI / custom OpenAI-compatible endpoint: allow exactly its host:port.
egress_collect_base_url

# Add always-allowed domains
DOMAINS+=("${ALWAYS_ALLOWED[@]}")

log "Provider: $PROVIDER, Model: $MODEL"
log "Allowed domains: ${DOMAINS[*]}"

for domain in "${DOMAINS[@]}"; do
    ips=$(resolve_domain "$domain")
    if [[ -z "$ips" ]]; then
        log "WARNING: Could not resolve $domain"
        continue
    fi
    for ip in $ips; do
        ALLOWED_IPS+=("$ip")
        log "Allowing $domain -> $ip"
    done
done

if [[ ${#ALLOWED_IPS[@]} -eq 0 ]]; then
    log "ERROR: No IPs resolved, refusing to start"
    exit 1
fi

egress_apply_iptables

log "Iptables configured. Starting Hermes..."
# Не логируем полный ORIGINAL_CMD: в нём аргумент `-z <полный prompt задачи>`.
# Логируем только безопасное описание: число аргументов и имена флагов.
cmd_flags=()
for arg in "${ORIGINAL_CMD[@]}"; do
    case "$arg" in
        -*) cmd_flags+=("$arg") ;;
    esac
done
log "Command: ${#ORIGINAL_CMD[@]} args, flags: ${cmd_flags[*]:-<none>} (prompt and values not logged)"

# Let the image's wrapper drop privileges to the remapped hermes user and exec
# the requested Hermes command.
exec /opt/hermes/docker/main-wrapper.sh "${ORIGINAL_CMD[@]}"