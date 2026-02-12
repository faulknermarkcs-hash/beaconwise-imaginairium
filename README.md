# ImaginAIrium (MVP)

ImaginAIrium is the **product layer** built on BeaconWise **TEK** (kernel) and **Commons (M3)** (service).

- **TEK**: governance runtime + EPACK cryptographic integrity primitives (open source)
- **Commons (M3)**: multi-user workspace APIs + gateway enforcement + ledger storage (open source)
- **ImaginAIrium**: opinionated UX + orchestration patterns + enterprise-ready packaging (proprietary by default)

## Repo layout in this workspace

This zip is a **dev workspace** with three folders:

- `tek/` — BeaconWise TEK
- `commons/` — Ecosphere Commons (Milestone 3)
- `imaginairium/` — NEW: the product repo scaffold you start building now

## Run locally (dev)

1) Start Commons API (FastAPI):

```bash
cd commons
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.api.main:app --reload --port 8080
```

2) Start ImaginAIrium UI (Streamlit):

```bash
cd imaginairium
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export IMAGINAIRIUM_COMMONS_URL=http://127.0.0.1:8080
streamlit run src/imaginairium/app.py
```

## What you build next

- A thin product UX over the Commons APIs (workspaces/sessions/artifacts)
- A “governed publish” flow that surfaces TEK checkpoint results + EPACK exports
- An “Auditor mode” panel that exports `chain.json` + `keys.json` and runs `tek-audit` verification

See `docs/MVP.md`.
