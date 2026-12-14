# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief (JSON and Markdown) using the Adzuna Jobs API and Gemini.

All quantitative metrics (counts, medians, quartiles, disclosure share, employer concentration, skill frequencies, confidence tags, and hiring outlook) are computed deterministically in Python. The LLM handles intake parsing, clarity evaluation, tool-argument selection (with country and location locked by code), per-posting skill extraction, and narrative prose verified against computed statistics.

See [WRITEUP.md](WRITEUP.md) for the short architecture and evaluation write-up.

## Graph Architecture

Generated directly from `graph.build_graph().get_graph().draw_mermaid()`:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	check_clarity(check_clarity)
	ask_user(ask_user)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_postings(fetch_postings)
	clean_postings(clean_postings)
	broaden_search(broaden_search)
	analyse_batch(analyse_batch)
	merge_analyses(merge_analyses)
	compute_stats(compute_stats)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> merge_analyses;
	approve_plan --> fetch_postings;
	ask_user --> intake;
	broaden_search --> fetch_postings;
	check_clarity -.-> ask_user;
	check_clarity -.-> plan_search;
	clean_postings -.-> analyse_batch;
	clean_postings -.-> broaden_search;
	clean_postings -.-> compute_stats;
	compute_stats --> write_brief;
	fetch_postings --> clean_postings;
	intake --> check_clarity;
	merge_analyses --> compute_stats;
	plan_search -.-> approve_plan;
	plan_search -.-> fetch_postings;
	write_brief --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Setup

Requires Python 3.11+ (tested on Python 3.14).

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and fill in `GEMINI_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`. Model provider and model names (`LLM_PROVIDER`, `LLM_MODEL`, `FALLBACK_LLM_MODEL`) are read from `.env`.

## How to Run

### CLI (interactive pauses)

```bash
python cli.py --request "Engineer, Texas"
```

### CLI (auto-approve clear requests)

```bash
python cli.py --request "Data Analyst, Bangalore" --auto-approve
```

Pass `--save-dir samples/<name>` to write `brief.md`, `brief.json`, `qa.json`, `dropped_titles.json`, and `run_summary.json`.

### Streamlit UI

```bash
streamlit run app.py
```

The UI keeps the compiled graph, `MemorySaver` checkpointer, and `thread_id` in `st.session_state` so Streamlit reruns resume paused `interrupt()` runs cleanly, and provides JSON and Markdown downloads.

### Offline Unit Tests

```bash
pytest -v
```

## Thresholds and Heuristics

All thresholds live in `config.py`:

- **Broadening floor (`MIN_RELEVANT_POSTINGS = 30`):** After deduplicating by ID and normalised `(title, company, location)` and filtering out irrelevant titles, the agent aims for at least 30 postings to match the High-confidence sample floor. If fewer than 30 remain, it broadens at most twice: attempt 1 widens `max_days_old` (30 -> 90) and adds title variants; attempt 2 widens `location` (up to country-wide) without ever changing `country_code`.
- **Confidence tags:**
  - *Demand:* `High` at `>= 30` relevant postings with top-3 employer share `< 70%`; `Medium` at `10–29` or `>= 30` with higher concentration; `Low` at `< 10`.
  - *Compensation:* Uses `disclosed_pay_count` (excluding `salary_is_predicted` and implausible outliers), never total postings. `< 5` suppresses median and band; `5–9` shows directional figures at `Low` confidence; `10–29` is `Medium`; `>= 30` with `P75/P25 <= 2.5` is `High`.
  - *Skills:* `Low` when analysed postings `< 10` or when the top skill appears in `< 20%` of postings; otherwise `Medium` for `10–29` or `High` at `>= 30` with no failed batches, and capped at `Medium` whenever descriptions are truncated snippets.
  - *Skill recommendations:* Only skills appearing in at least 3 postings (`MIN_SKILL_RECOMMENDATION_COUNT = 3`) are recommended.
- **Hiring outlook (heuristics, not validated benchmarks):**
  - If `relevant_postings < 10`, scoring is skipped and the outlook defaults to `Competitive` with a thin-evidence reason (never `Favourable` on thin data).
  - Otherwise, a 0–3 score sums: `+1` estimated relevant matches (`adzuna_total_count * (relevant / fetched)`) `>= 200`; `+1` 7-day posting share `>= 1.5x` an even spread over `max_days_old`; `+1` `relevant_postings >= 30` and top-3 employer share `< 45%`. Mapping: `3` = `Hard to fill`, `1–2` = `Competitive`, `0` = `Favourable`.

## Known Limitations

- **500-character snippet truncation:** Adzuna search descriptions are truncated to 500 characters. In the Bangalore Data Analyst sample, `Excel` and `Tableau` did not appear in the 500-char snippets (whether they appeared later in the full postings is likely but unverified because we do not scrape external job pages). Extracted skill counts are lower bounds (reported with real counts, e.g. `"mentioned in at least 6 of 62 postings"`) and skills confidence is capped at `Medium`.
- **Sparse pay disclosure:** In markets such as India, few postings disclose non-predicted pay (e.g. 4 of 62 in the Bangalore sample). Predicted salaries are always excluded, and bands are omitted when fewer than 5 real salaries are present.
- **Demand-side visibility only:** Job postings show active hiring demand, not candidate supply, application rates, or offer acceptance.
- **Adzuna licensing:** This project uses Adzuna's free developer API (14-day trial); commercial use requires an Adzuna commercial licence.
- **In-memory checkpointer:** Uses LangGraph `MemorySaver`, so active paused threads do not survive a process restart.
