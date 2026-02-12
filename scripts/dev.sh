#!/usr/bin/env bash
set -euo pipefail

# Dev helper: starts ImaginAIrium UI against a running Commons instance.

export IMAGINAIrium_COMMONS_URL=${IMAGINAIrium_COMMONS_URL:-http://localhost:8000}

python -m streamlit run src/imaginairium/app.py
