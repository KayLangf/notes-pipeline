#!/bin/zsh
#
# Wrapper invoked by com.notes-pipeline.index-notes.plist (launchd).
# See run_filing_agent.sh for why this sources a private env file instead
# of relying on the plist or the ambient shell environment.

set -euo pipefail

cd "$HOME/notes-pipeline"

if [ -f "$HOME/.notes-pipeline.env" ]; then
    source "$HOME/.notes-pipeline.env"
fi

exec /usr/bin/python3 "$HOME/notes-pipeline/index_notes.py"
