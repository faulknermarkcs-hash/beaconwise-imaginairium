# ImaginAIrium MVP Definition (Draft 0.2)

This doc is the **product contract** for the first usable ImaginAIrium experience.

## 0. Scope boundary (non‑negotiable)

- **TEK** is the kernel. It must remain **independently verifiable** and **never be crippled** to serve the product.
- **Commons (M3)** is the open service layer that *uses* TEK to enforce identity, policy, ledger integrity, and safety gates.
- **ImaginAIrium** is the product UX and orchestration patterns that sit on top.

ImaginAIrium may evolve quickly. TEK should change slowly.

## 1. Product essence

ImaginAIrium is a governed AI co‑creation workspace where ideas become **auditable, adversarially tested outputs** instead of opaque answers.

This is not:
- a chatbot skin
- a generic “AI wrapper”
- a governance dashboard

This is:
- a collaborative reasoning workspace with **visible validation**, **role separation**, and **exportable audit proof**.

## 2. Primary user loop (MVP)

1) **Open / create a workspace**
- Create workspace
- Invite collaborator
- See membership/roles

2) **Start a governed session**
- Choose intent (Explore / Build / Critique / Validate)
- Optional: upload artifact(s)
- Select AI participants/providers (if configured)

3) **Deliberate**
- Messages show attribution (human vs AI; which role; which provider)
- Role rotation is visible
- Disagreements are normal and preserved

4) **Checkpoint**
- A user triggers a checkpoint (“Publish candidate”)
- TEK/Commons enforces gates (TEK‑01/02 etc.)
- Outcome is **PASS / DEFER / FAIL** with reasons

5) **Publish governed output**
- A publishable artifact (text/code bundle) is produced
- User can export **chain.json + keys.json** and run `tek-audit`

## 3. Strict MVP feature set

### Workspace
- Workspaces list/create
- Member invites
- Member role changes (if authorized)

### Session
- Create session
- Post message
- View message thread
- Checkpoint + publish

### Audit & verification
- View EPACK/ledger summary for a session
- Export chain + keys
- “Auditor mode” instructions to run CLI verification

### Security baseline (must remain true)
- Identity from token only (no body principal injection)
- Secrets scanning on content paths (RED‑01)
- Sandbox isolation best‑effort (SBX‑01/02)
- Hash chain + signatures verifiable (LED‑02)

## 4. Explicit non‑goals (MVP)

- SSO / SCIM / enterprise directory
- Complex billing or subscription logic
- Marketplace / plugins
- Heavy UI polish / design system completeness
- Automated “decision authority” without human override

## 5. Success criteria

MVP is “alive” when a user can:
- complete one governed session end‑to‑end
- generate a publishable output
- export and verify the audit chain externally
- collaborate (at least one other human or one configured AI)

## 6. Repository relationship

**Recommended structure (for now):**
- `beaconwise-tek/` — open source
- `ecosphere-commons/` — open source, depends on TEK
- `imaginairium/` — product repo, depends on Commons (and indirectly TEK)

This workspace zip just co-locates them for convenience.

