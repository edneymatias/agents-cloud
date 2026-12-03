#!/usr/bin/env bash
set -uo pipefail

RID="${1:-}"
PROMPT="${2:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z $RID ]]; then
  echo "Usage: launch_agent.sh <recipe-id>" >&2
  read -r -p "Press Enter to close..."
  exit 1
fi

[[ $PWD == "$HOME" && -d $HOME/Work ]] && cd "$HOME/Work"

mapfile -t ov < <(python3 -B "$SCRIPT_DIR/cloud_ai.py" overlay pi "$RID")
if (( ${#ov[@]} != 3 )); then
  echo "Failed to generate pi overlay for '$RID'." >&2
  read -r -p "Press Enter to close..."
  exit 1
fi

extra=()
if ! python3 -B -c 'import json, os, sys; d = json.load(open(os.path.join(sys.argv[1], ".local/state/omarchy/cloud-models/status.json"))); sys.exit(0 if d.get("models", {}).get(sys.argv[2], {}).get("reasoning") else 1)' "$HOME" "$RID" 2>/dev/null; then
  extra+=(--thinking off)
fi

if [[ -n $PROMPT ]]; then
  pi --extension "${ov[0]}" --provider "${ov[1]}" --model "${ov[2]}" "${extra[@]}" "$PROMPT"
else
  pi --extension "${ov[0]}" --provider "${ov[1]}" --model "${ov[2]}" "${extra[@]}"
fi
rc=$?
if (( rc != 0 )); then
  echo ""
  echo "pi exited with code $rc" >&2
  read -r -p "Press Enter to close..."
fi
exit "$rc"
