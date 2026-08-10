#!/bin/zsh
#
# Wrapper invoked by com.notes-pipeline.filing-agent.plist (launchd).
#
# launchd jobs run in a bare environment — no ~/.zshrc, no shell profile —
# so API keys have to be loaded explicitly here rather than assumed to
# already be in the environment. Keep real secrets out of the plist itself
# (it's a plaintext XML file); this sources them from a private dotfile
# instead. See .env.example in this directory.

set -euo pipefail

cd "$HOME/notes-pipeline"

if [ -f "$HOME/.notes-pipeline.env" ]; then
    source "$HOME/.notes-pipeline.env"
fi

exec /usr/bin/python3 "$HOME/notes-pipeline/filing_agent.py"
