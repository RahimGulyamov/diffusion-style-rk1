#!/bin/zsh
# Двойной щелчок в Finder запускает обе ветви и открывает только свежую пару.
set -eu
cd -- "$(dirname -- "$0")"
if [[ -x .venv/bin/python ]]; then
  interpreter=.venv/bin/python
elif [[ -x ../.venv-diffusion/bin/python ]]; then
  interpreter=../.venv-diffusion/bin/python
else
  print "Не найдено окружение проекта. Для подготовки см. README.md."
  exit 1
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
"$interpreter" -u live_demo.py "$@"
