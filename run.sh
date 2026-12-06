#!/usr/bin/env bash
# Wrapper run.sh in root directory delegating to realtime_replay/run.sh
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$DIR/realtime_replay/run.sh" "$@"
