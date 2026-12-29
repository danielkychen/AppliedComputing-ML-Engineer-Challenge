#!/bin/sh
# Runs the OpenBao agent once, inside the `vault-agent` container.
#
# stdin: the token on the first line, then one secret name per line.
# stdout: a tar archive with one rendered file per secret.
# The agent renders into a private folder under TMPDIR, which is tmpfs in the
# container. Its log goes to stderr.
set -eu

config_dir=${VAULT_AGENT_CONFIG_DIR:-/etc/vault-agent}
umask 077
work=$(mktemp -d "${TMPDIR:-/tmp}/vault-agent.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' INT TERM

IFS= read -r token || true
if [ -z "$token" ]; then
    echo "vault-agent: no token on stdin" >&2
    exit 64
fi
printf '%s' "$token" >"$work/token"
unset token

mkdir "$work/out" "$work/templates"
sed "s#WORK_DIR#$work#g" "$config_dir/agent.hcl" >"$work/agent.hcl"

count=0
while IFS= read -r name; do
    case "$name" in
    "" | [.-]* | *[!A-Za-z0-9_.-]*)
        echo "vault-agent: invalid secret name" >&2
        exit 64
        ;;
    esac
    sed "s#SECRET_NAME#$name#g" "$config_dir/secret.tmpl" >"$work/templates/$name"
    cat >>"$work/agent.hcl" <<EOF

template {
  source               = "$work/templates/$name"
  destination          = "$work/out/$name"
  perms                = "0600"
  backup               = false
  error_on_missing_key = true
}
EOF
    count=$((count + 1))
done

if [ "$count" -eq 0 ]; then
    echo "vault-agent: no secret names on stdin" >&2
    exit 64
fi

if ! timeout "${VAULT_AGENT_TIMEOUT:-60}" bao agent -config="$work/agent.hcl" >&2; then
    echo "vault-agent: the agent failed to render the secrets" >&2
    exit 1
fi

for template in "$work/templates/"*; do
    name=${template##*/}
    if [ ! -f "$work/out/$name" ]; then
        echo "vault-agent: $name was not rendered" >&2
        exit 1
    fi
done

cd "$work/out"
# shellcheck disable=SC2035 # Names can't start with "-".
tar -cf - *
