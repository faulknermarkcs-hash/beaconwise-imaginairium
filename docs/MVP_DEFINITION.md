# ImaginAIrium — MVP Definition

Built on **BeaconWise TEK** (kernel) + **Commons (M3)** (service)

Version: Draft 0.2

## 1. Product essence

ImaginAIrium is a governed AI co‑creation workspace where ideas become **auditable, adversarially tested outputs** rather than opaque chatbot replies.

ImaginAIrium is **not**:
- a general chatbot
- a thin model wrapper
- a governance dashboard

ImaginAIrium **is**:
- a collaborative reasoning workspace where governance is **experienced** as part of the workflow.

## 2. Core loop (MVP)

1) **Enter a workspace**
- create/select a workspace
- invite collaborators

2) **Start a governed session**
- declare an intent (explore/build/critique/validate)
- optionally attach artifacts (repo/zip/files)

3) **Deliberate with multiple agents**
- visible role rotation (builder / challenger / verifier / arbiter)
- humans can intervene at any time
- no AI self‑judges (TEK‑02)

4) **Checkpoint (governance gate)**
- deterministic routing + validators
- outcomes: PASS / DEFER / FAIL

5) **Publish governed output**
- output bundle includes EPACK chain + export for auditor verification

## 3. Strict MVP scope

### Must ship
- Workspace + session creation
- Invites + role assignment (Commons)
- Message thread UI
- Checkpoint action + status
- Audit export + viewer (minimal)
- Multi‑provider agent participation (at least 2 providers)
- Secrets scanning before storage/forwarding (RED‑01)

### Explicit non‑goals
- enterprise SSO/SCIM
- compliance reporting dashboards
- long‑running agent automation
- marketplace / plugin ecosystem
- "auto‑publish" authority

## 4. Repo boundaries (important)

**TEK (kernel, open source)**
- EPACK primitives + deterministic governance contracts
- cryptographic verification & schemas
- must remain usable independently of ImaginAIrium

**Commons (M3, open source)**
- multi‑user API service that enforces GW/AUTH/RED/LOG/SBX controls
- exposes stable REST + export formats

**ImaginAIrium (product, proprietary by default)**
- opinionated UX + orchestration patterns
- integrates with Commons via HTTP
- may offer enterprise deployment packaging

## 5. Freeze rule

Freeze the kernel interface when:
- auditor toolkit verifies real chains end‑to‑end
- export formats (`chain.json`, `keys.json`) are stable
- at least one external party can reproduce a verification run without trusting your app
