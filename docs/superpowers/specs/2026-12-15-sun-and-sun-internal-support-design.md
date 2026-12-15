# Sun and Sun: Internal Support Assistant (Phase 1) — Design

Date: 2026-12-15 · Status: draft, awaiting approval

## Intent and why

Sun and Sun staff answer customer questions by digging through the shared support
inbox and the shared Drive folder. Phase 1 turns the existing RAG project in this
repo into a **staff-only assistant**: a staff member asks a question, and gets a
cited answer drawn from those two sources.

Phase 2 (out of scope here) is a customer-facing assistant built from a curated,
approved subset of documents. Phase 1 is built so Phase 2 does not need a rewrite,
and so nothing internal can ever reach a customer.

## Goals

- Staff can log in and ask questions in English or Turkish and get answers with
  citations to the source email or Drive file.
- One admin connects the **shared support inbox** and the **shared Drive folder**
  and can re-crawl them on demand.
- All staff see the same shared knowledge base (documents indexed under
  `owner_id = "__global__"`, which the existing RBAC already makes visible to every
  logged-in user).
- Persona, intents, escalation wording and the evaluation set describe Sun and Sun,
  not a generic company or the AIESEC sample data.
- Escalation sends the case to a real human channel (see Escalation).

## Non-goals

- No customer-facing chat, no public URL, no customer accounts (Phase 2).
- No per-person mailboxes. Only the one shared inbox and one shared Drive folder.
- No new retrieval, memory or evaluation research. The existing pipeline stays.
- No rewrite of the parsers, chunker or React UI beyond branding and the changes
  listed below.

## Anti-goals (failure even if it technically works)

- Any content from outside the shared inbox and shared folder ends up in the
  shared knowledge base (e.g. an admin's personal mail).
- A staff answer without a citation, or a citation to a file the user cannot open.
- Secrets leaking: `.env` and `credentials.json` are git-ignored today and must stay so.

## Constraints from the existing project

- Stack stays: FastAPI, LangGraph, Qdrant, PostgreSQL, Groq, BGE-M3, React.
- Access model today: role `admin` or `user`. Admin uploads and crawls land in
  `__global__`; a normal user's queries are filtered to `[own id, "__global__"]`
  (`file_processor/api.py`, around lines 1089-1103 and 2415-2420).
- Crawlers sign in with Google OAuth as one account and index what it can see
  (`crawlers/auth.py`). The connected Google account therefore decides the
  scope of the knowledge base.
- Google OAuth consent screen is in "test user" mode in the current setup.

## Approaches considered

1. **Rebrand in place, one assistant over everything.** Fastest, but a future
   customer chat would share the same data with no separation.
2. **Internal first, customer-facing later (chosen).** Staff-only now, using the
   existing login and roles; customer version later from a curated subset.
3. **Two audiences from day one.** Cleanest end state, most work before anything
   is usable.

Chosen: 2, by Majd. Reason: the repo already supports staff-only access, and email
is the riskiest source to ever put in front of customers.

## Design decisions (as decided)

- **Sources:** the shared support inbox and one shared Drive folder.
- **Users:** staff log in with the existing accounts; admins manage crawls.

## Design decisions (my calls — please check)

1. **Connect a dedicated Google account** (e.g. a service mailbox that has the
   shared inbox and read access to the shared folder), not a person's account.
   This is how the existing crawlers keep personal mail out of the index.
2. **Crawl scope is restricted in config**, not by trust: the Gmail crawl is pinned
   to one label or query for the shared inbox, and the Drive crawl to one folder id.
   Both are set in `.env` and rejected if a request tries to widen them.
3. **Admin crawls always write to `__global__`.** Normal staff users cannot upload
   or crawl.
4. **Intents** are replaced with Sun and Sun categories. The seven generic ones
   stay as the starting list; the real list is set from a sample of actual
   inbox subjects (see Open for the builder).
5. **Escalation** posts to one human channel. Default: an email to a support
   address configured in `.env`. The "within 1 business day" promise in the
   messages is kept only if that matches the team's real practice.
6. **Turkish:** answer in the language of the question (the pipeline already does
   this); add Turkish test questions to the evaluation set.
7. **Branding:** persona text in `CUSTOMER_SUPPORT_PERSONA` is rewritten for an
   internal colleague-to-colleague tone ("assistant for the Sun and Sun support team"),
   not a customer-facing tone.
8. **Evaluation set:** `eval_testset.json` (AIESEC questions) is replaced by
   30-50 real Sun and Sun questions with reference answers, written by the team.

## Work, in order

1. Configuration: pin crawl scope; make the target Google account and folder
   ids configuration, not code.
2. Crawl the shared inbox and folder as admin; verify everything lands in `__global__`.
3. Rewrite persona, intents, escalation messages and the UI branding.
4. Add the escalation channel (email to support address).
5. Replace the evaluation set; run the existing evaluation scripts and record a baseline.
6. Housekeeping: fix the README (it names scripts that do not exist, e.g.
   `scripts/ingest.py`, `scripts/evaluate.py`), remove the pasted admin JWT from
   the comment in `.env`, and rotate it.

## Left to the builder

- Exact label/query and folder id (need the real shared inbox and folder).
- The final intent list, after reading real inbox subjects.
- How the escalation email is sent (SMTP vs Gmail API from the service account).
- Hosting (stays local for Phase 1 unless the team wants a shared server).

## Risks

- If the connected account can see more than the shared inbox, it will be indexed.
  Mitigated by decision 2 and by checking the indexed document list after the first crawl.
- Email threads can contain customer personal data. Staff-only access limits this
  for Phase 1; Phase 2 must filter it out before anything is customer-visible.
- Free-tier Groq rate limits may slow large first crawls and evaluation runs.
