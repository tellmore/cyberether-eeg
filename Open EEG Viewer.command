#!/bin/zsh
set -eu
exec /usr/bin/python3 "${0:A:h}/tools/open_viewer.py" "$@"
