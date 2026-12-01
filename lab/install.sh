#!/usr/bin/env bash
set -euo pipefail
project_repo=$(git rev-parse --show-toplevel)
root=$(dirname "$project_repo")
[[ "$project_repo" = "$root/bootstrap" ]] || { echo 'Use a dedicated ROOT/bootstrap checkout.'; exit 1; }
host=$(hostname -s)
worker=${1:-$host}
[[ "$worker" = "$host" ]] || { echo "Worker $worker does not match this host ($host)." >&2; exit 1; }
python_bin=$(python -c 'import sys; print(sys.executable)')
mkdir -p "$root/jobs"
command -v crontab >/dev/null || { echo "crontab is required." >&2; exit 1; }
delivery=${DISID_DELIVERY:-pr}
case "$delivery" in
  branch) ;;
  pr) gh auth status --hostname github.com ;;
  *) echo "Expected DISID_DELIVERY to be branch or pr." >&2; exit 1 ;;
esac
"$python_bin" -c 'import numpy'
git -C "$project_repo" ls-remote --exit-code origin refs/heads/lab-requests >/dev/null
{
  printf '#!/usr/bin/env bash\nset -eu\n'
  printf 'export PATH=%q DISID_RUNNER_ROOT=%q DISID_WORKER=%q GIT_TERMINAL_PROMPT=0 GH_PROMPT_DISABLED=1\n' "$PATH" "$root" "$worker"
  printf 'export DISID_DELIVERY=%q\n' "$delivery"
  if [[ -n ${SSH_AUTH_SOCK:-} ]]; then
    printf 'export SSH_AUTH_SOCK=%q\n' "$SSH_AUTH_SOCK"
  fi
  if [[ -n ${SSL_CERT_FILE:-} ]]; then
    printf 'export SSL_CERT_FILE=%q\n' "$SSL_CERT_FILE"
  fi
  printf 'export NINEREC_ROOTS=%q NINEREC_ARTIFACT_ROOTS=%q\n' "${NINEREC_ROOTS:-}" "${NINEREC_ARTIFACT_ROOTS:-}"
  printf 'exec %q -u %q scan\n' "$python_bin" "$project_repo/lab/runner.py"
} > "$root/scan-once.sh"
chmod 700 "$root/scan-once.sh"
"$root/scan-once.sh" >> "$root/scan.log" 2>&1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if ! LC_ALL=C crontab -l >"$tmp/old" 2>"$tmp/error"; then
  grep -qi 'no crontab for' "$tmp/error" || { cat "$tmp/error"; exit 1; }
fi
entry="* * * * * \"$root/scan-once.sh\" >> \"$root/scan.log\" 2>&1 # disid-lab"
if ! grep -Fxq "$entry" "$tmp/old"; then
  { cat "$tmp/old"; printf '\n%s\n' "$entry"; } > "$tmp/new"
  crontab "$tmp/new"
fi
echo "Worker $worker scans every minute. Log: $root/scan.log"
