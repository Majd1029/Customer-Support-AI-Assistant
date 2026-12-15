# Sun and Sun Internal Support Assistant (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the existing RAG project into a staff-only assistant that answers from one shared support inbox and one shared Drive folder, with Sun and Sun wording and a real escalation channel.

**Architecture:** Keep the pipeline unchanged. Add a thin crawl-scope guard in front of the existing `/crawl/gmail` and `/crawl/drive` endpoints so only the configured inbox query and Drive folder can be indexed, always under `owner_id="__global__"`. Replace persona, intents and escalation wording, add an email notifier called from the escalation nodes, and replace the evaluation set.

**Tech Stack:** Python 3.10+, FastAPI, LangGraph, pytest, smtplib (stdlib), React/TypeScript (branding strings only).

**Spec:** `docs/superpowers/specs/2026-12-15-sun-and-sun-internal-support-design.md`

## Global Constraints

- Staff-only. No customer-facing endpoint, page or account is added.
- Shared KB means chunks stamped `owner_id = "__global__"`; normal users are already filtered to `[own id, "__global__"]` (`file_processor/api.py` ~2415, ~2575, ~2885).
- Only role `admin` may start crawls (`require_admin`, unchanged).
- Crawl scope comes from `.env`, never from the request: `SUPPORT_GMAIL_QUERY`, `SUPPORT_DRIVE_FOLDER_ID`. Escalation target: `SUPPORT_ESCALATION_EMAIL`, with `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`.
- `.env` and `credentials.json` stay git-ignored; never commit them or print their values.
- Answers stay in the language of the question (English or Turkish).
- Follow existing style: loguru logging, `from __future__ import annotations`, ruff line length 110.

## Review Focus

- Request tries to widen scope (`label="INBOX"`, a different `folder_id`, empty query): the configured scope still wins.
- Env var for scope is missing or blank: the crawl endpoint returns 503 with a clear message instead of crawling everything.
- A crawl request carries someone else's `user_id`: chunks are still tagged `__global__`.
- Escalation email fails (SMTP down, address unset): the chat answer and escalation SSE event still go out; failure is logged, not raised.
- Turkish text with characters like `ı`, `ş`, `ğ` in an escalation email subject/body is sent intact (UTF-8).

---

### Task 1: Pin the crawl scope to the shared inbox and folder

**Files:**
- Create: `file_processor/crawl_scope.py`
- Modify: `file_processor/api.py` (the `start_gmail_crawl` and `start_drive_crawl` handlers, ~3765-3806)
- Test: `tests/test_crawl_scope.py`

**Interfaces:**
- Produces: `class CrawlScopeError(RuntimeError)`;
  `enforce_gmail_scope(config: dict, env: Mapping[str, str] | None = None) -> dict`;
  `enforce_drive_scope(config: dict, env: Mapping[str, str] | None = None) -> dict`.
  Both return a copy of `config` with scope fields overwritten and `user_id="__global__"`; both raise `CrawlScopeError` when the env value is missing or blank.

- [ ] **Step 1: Write the failing tests** in `tests/test_crawl_scope.py`:
  - `test_gmail_scope_overrides_request_query`: env `{"SUPPORT_GMAIL_QUERY": "label:support-shared"}`, config `{"label": "INBOX", "query": "from:ceo@x.com", "user_id": "u1"}` → result `query == "label:support-shared"`, `label is None`, `user_id == "__global__"`.
  - `test_drive_scope_overrides_folder_id`: env `{"SUPPORT_DRIVE_FOLDER_ID": "F123"}`, config `{"folder_id": "OTHER"}` → `folder_id == "F123"`, `user_id == "__global__"`.
  - `test_missing_or_blank_env_raises` (parametrised over gmail/drive, env missing and `"  "`): `pytest.raises(CrawlScopeError)`.
  - `test_other_fields_preserved`: `max_results`, `after`, `before` survive unchanged.

- [ ] **Step 2: Run** `pytest tests/test_crawl_scope.py -v`. Expected: FAIL (module not found).

- [ ] **Step 3: Implement `file_processor/crawl_scope.py`** with the signatures above. Read `os.environ` when `env is None`. Strip values before checking blank.

- [ ] **Step 4: Run** `pytest tests/test_crawl_scope.py -v`. Expected: PASS.

- [ ] **Step 5: Wire into `api.py`.** In both crawl handlers, replace `config = req.model_dump()` with `config = enforce_*_scope(req.model_dump())`, catching `CrawlScopeError` and raising `HTTPException(503, detail=str(exc))`. Then check how `_run_crawler` passes `user_id` to `/upload`; if the crawler's `owner_id` form field is not taken from `config["user_id"]`, make it so. Add a test in the same file that asserts the `owner_id` handed to upload is `"__global__"` (call the smallest function that builds the upload form fields, or extract one).

- [ ] **Step 6: Run** `pytest tests/test_crawl_scope.py tests/test_admin_rbac.py -v`. Expected: PASS.

- [ ] **Step 7: Commit** `git add file_processor/crawl_scope.py file_processor/api.py tests/test_crawl_scope.py && git commit -m "feat: pin crawls to shared inbox and folder"`

---

### Task 2: Sun and Sun persona and intents

**Files:**
- Modify: `file_preparation/generation/answer_generator.py` → `CUSTOMER_SUPPORT_PERSONA` (~line 448)
- Modify: `file_preparation/intent/classifier.py` → `INTENTS` (~line 58)
- Test: `tests/test_intents.py`

**Interfaces:**
- Consumes: existing `classify_intent(question, groq_client=None, ...) -> IntentResult`, `INTENTS: dict[str, str]`.
- Produces: unchanged names. `INTENTS` keeps the keys `escalation_request` and `general` (code depends on them) and `complaint`.

- [ ] **Step 1: Write failing tests** in `tests/test_intents.py`:
  - `test_required_intent_keys_present`: `{"escalation_request", "complaint", "general"} <= set(INTENTS)`.
  - `test_every_intent_has_description`: all values non-empty strings.
  - `test_fast_path_escalation_still_works`: `classify_intent("I want to speak to a manager").escalate_now is True` (no Groq call needed).
  - `test_persona_is_internal_tone`: `"Sun and Sun" in CUSTOMER_SUPPORT_PERSONA` and `"support team" in CUSTOMER_SUPPORT_PERSONA`.
  - `test_persona_keeps_grounding_rule_compatibility`: persona does not contain the words "ignore" or "guess" (it must not weaken the STRICT RULES that follow it).

- [ ] **Step 2: Run** `pytest tests/test_intents.py -v`. Expected: persona tests FAIL.

- [ ] **Step 3: Rewrite `CUSTOMER_SUPPORT_PERSONA`** as an assistant for the Sun and Sun support team: colleague-to-colleague, concise, always point to the source email or file. Keep `{}`-free (it is concatenated, not formatted).

- [ ] **Step 4: Update `INTENTS` descriptions** to Sun and Sun categories. Start from the existing seven; if the owner supplies real inbox subjects, add or rename non-reserved intents. Reserved keys above must not be removed.

- [ ] **Step 5: Run** `pytest tests/test_intents.py -v`. Expected: PASS.

- [ ] **Step 6: Commit** `git commit -am "feat: Sun and Sun persona and intents"` (add the new test file too).

---

### Task 3: Escalation to a human by email

**Files:**
- Create: `file_preparation/escalation/notifier.py`
- Modify: `file_preparation/rag_graph/nodes.py` (`verdict_node` ~line 560, `pre_escalation_node` ~line 589)
- Modify: `file_preparation/escalation/handler.py` (`_MESSAGES`; keep keys)
- Test: `tests/test_escalation_notifier.py`

**Interfaces:**
- Consumes: `EscalationDecision` (`should_escalate`, `reason`, `message`, `trigger`) from `handler.py`.
- Produces: `notify_escalation(decision: EscalationDecision, question: str, user: str | None = None, env: Mapping[str, str] | None = None) -> bool`. Returns `True` if sent, `False` on any failure or missing config. Never raises.

- [ ] **Step 1: Write failing tests** (mock `smtplib.SMTP` with `unittest.mock.patch`):
  - `test_sends_email_to_configured_address`: env has all five vars; assert `send_message` called once and the message `To` equals `SUPPORT_ESCALATION_EMAIL`.
  - `test_subject_and_body_include_reason_and_question`: subject contains `decision.reason`; body contains the question text.
  - `test_turkish_text_is_utf8`: question `"Müşteri şikayeti: ığ"` round-trips (`msg.get_content()` contains it).
  - `test_missing_config_returns_false_without_raising`: empty env → `False`, SMTP never constructed.
  - `test_smtp_error_returns_false`: SMTP raises `OSError` → `False`, no exception.

- [ ] **Step 2: Run** `pytest tests/test_escalation_notifier.py -v`. Expected: FAIL.

- [ ] **Step 3: Implement `notify_escalation`** with `email.message.EmailMessage`, STARTTLS on the configured port, run in the caller's thread. Log failures with loguru at warning level, never include `SMTP_PASSWORD`.

- [ ] **Step 4: Run** the tests again. Expected: PASS.

- [ ] **Step 5: Wire into `nodes.py`.** In `pre_escalation_node` and in the escalation branch of `verdict_node`, call `notify_escalation(...)` via `asyncio.get_event_loop().run_in_executor` so SMTP never blocks the stream (`verdict_node` is sync today; make the notify call fire-and-forget on a thread, e.g. `threading.Thread(daemon=True)`). Pass `state["question"]`. The SSE `escalation` event must be emitted regardless of the result.

- [ ] **Step 6: Edit `_MESSAGES` wording** to be staff-facing (e.g. "I've sent this to the support lead"). Keep the dictionary keys. Drop the "within 1 business day" promise unless the owner confirms it.

- [ ] **Step 7: Run** `pytest -q`. Expected: all pass.

- [ ] **Step 8: Commit** `git commit -am "feat: email escalation to support team"` (include the new files).

---

### Task 4: Sun and Sun evaluation set

**Files:**
- Modify: `eval_testset.json`
- Test: `tests/test_eval_testset.py`

**Interfaces:**
- Produces: list of objects `{"question": str, "reference": str, "source": str, "section": str}` (same keys as today; `scripts/evaluate_rag.py` and `scripts/langsmith_eval.py` read them).

- [ ] **Step 1: Write the test** `tests/test_eval_testset.py`:
  - `test_has_at_least_30_items`.
  - `test_every_item_has_required_keys_and_nonempty_question_reference_source`.
  - `test_at_least_5_turkish_questions`: count items whose question contains any of `ığüşöçİĞÜŞÖÇ`.
  - `test_no_aiesec_sample_data_left`: no item's `source` contains "AIESEC" or "Tunisia" (case-insensitive).

- [ ] **Step 2: Run** it. Expected: FAIL (set is still AIESEC).

- [ ] **Step 3: The Sun and Sun team writes 30-50 real questions** with reference answers and the source file or email subject. This content cannot be invented by the implementer; pause here and ask the owner. Replace the file contents.

- [ ] **Step 4: Run** the test. Expected: PASS.

- [ ] **Step 5: Run the existing evaluation** `python scripts/evaluate_rag.py` against the indexed shared KB and save the output as the baseline in `docs/superpowers/baselines/2026-12-baseline.md` (scores only, no email content).

- [ ] **Step 6: Commit** `git add eval_testset.json tests/test_eval_testset.py docs/superpowers/baselines && git commit -m "test: Sun and Sun evaluation set and baseline"`

---

### Task 5: Branding and housekeeping

**Files:**
- Modify: `rag-ui/index.html`, `rag-ui/src/components/LoginScreen.tsx`, `rag-ui/src/components/Sidebar.tsx` (titles and visible product name only; find with `grep -rn "Customer Support\|RAG" rag-ui/src rag-ui/index.html`)
- Modify: `README.md`
- Modify: `.env` (local only, not committed)

- [ ] **Step 1: Replace visible product name** in the UI files with "Sun and Sun Support Assistant". No layout or logic changes.

- [ ] **Step 2: Build check.** Run `cd rag-ui && npm run build`. Expected: succeeds.

- [ ] **Step 3: Fix the README.** Remove the references to `scripts/ingest.py` and `scripts/evaluate.py`, replace with the real scripts (`scripts/evaluate_rag.py`, `scripts/langsmith_eval.py`, `scripts/create_admin.py`). Add the new env vars from Global Constraints to the configuration table. State that Phase 1 is staff-only. Fix the server command to the one in `.env` comments (`uvicorn api:app` from `file_processor/`) or confirm which one works.

- [ ] **Step 4: Remove the pasted admin JWT** from the comment block at the bottom of `.env`, then create a fresh admin with `python scripts/create_admin.py` and invalidate the old token by changing `JWT_SECRET`. This is local only; do not commit `.env`.

- [ ] **Step 5: Verify no secret is tracked:** `git ls-files | grep -E "^(\.env|credentials\.json)$"`. Expected: no output.

- [ ] **Step 6: Commit** `git add rag-ui README.md && git commit -m "chore: Sun and Sun branding and README fixes"`

---

### Task 6: End-to-end check with the real shared sources

**Files:** none (verification only)

- [ ] **Step 1:** Set `SUPPORT_GMAIL_QUERY` and `SUPPORT_DRIVE_FOLDER_ID` in `.env` (owner supplies the values) and sign in with the dedicated Google account.
- [ ] **Step 2:** As admin, start both crawls from the UI. Expected: both jobs reach `done`.
- [ ] **Step 3:** `GET /index/documents` as admin. Expected: every document is `owner_id = "__global__"`, and every source is from the shared inbox or folder. Anything else is a failure: stop and fix scope.
- [ ] **Step 4:** Log in as a normal staff user and ask three questions (two English, one Turkish). Expected: cited answers; the user sees the shared documents.
- [ ] **Step 5:** Ask "I want to speak to a manager". Expected: escalation event in the UI and an email at `SUPPORT_ESCALATION_EMAIL`.

---

## Self-review

- **Spec coverage:** scope pinning and `__global__` (Task 1); persona, intents (Task 2); escalation channel (Task 3); evaluation set and baseline (Task 4); README, branding, token cleanup (Task 5); shared-source verification (Task 6). Turkish is covered by Task 3 (UTF-8 email) and Task 4 (Turkish eval questions).
- **Open items the builder cannot settle:** real inbox query, Drive folder id, support email address, SMTP credentials, and the evaluation questions. Task 4 Step 3 and Task 6 Step 1 stop and ask.
- **Known uncertainty:** Task 1 Step 5 depends on how `_run_crawler` builds the upload call. The plan requires a test that proves `owner_id == "__global__"` rather than assuming it.
