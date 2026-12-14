# Talent Market Scout Agent: write-up

Tanmay Jain

## Architecture

The agent is a LangGraph `StateGraph` with 12 nodes:

`intake → check_clarity → ask_user → plan_search → approve_plan → fetch_postings → clean_postings → broaden_search → analyse_batch → merge_analyses → compute_stats → write_brief`

Two conditional edges make the main decisions. An unclear request goes to `ask_user`. Too few relevant postings (under 30) go to `broaden_search`, at most twice.

The typed state holds the request, the search plan, postings, batch results, statistics and the brief. Fields that grow across retries or parallel batches use reducers, so results are not overwritten. Postings are also deduplicated by ID as they accumulate.

My main design choice was to split the work. The model reads the request, chooses search arguments, extracts skills and writes the text. Python computes counts, salaries, confidence tags and the hiring outlook, so each figure can be traced and tested. Batches of 25 run in parallel with `Send`, three at a time, and a failed batch does not stop the run.

## Human-in-the-loop

The graph pauses in two places using `interrupt()`, and resumes on the same thread with `Command(resume=...)`, backed by `MemorySaver`.

- **Clarification:** only when the request is ambiguous. The answer goes back through `intake`, with at most two attempts before the agent records an assumption and continues.
- **Plan approval:** I can edit the search plan before anything is fetched. `--auto-approve` skips it.

Neither pause node calls a model or API, because a node runs again from its start on resume.

## Failure modes

- **Short descriptions.** The Adzuna descriptions I checked were cut at 500 characters. Skill counts are therefore low. Excel and Tableau did not appear at all in the Bangalore data, probably because of the cut, though I have not verified that.
- **Little salary data.** Only 4 of 62 relevant Bangalore postings disclosed pay in one run. Predicted salaries are excluded, and below five disclosed salaries no band is given.
- **Rough volume estimate.** Relevant matches are estimated from the share of fetched postings that were relevant. Later results may be less relevant, so this can overstate demand.
- **Run-to-run variation.** The planner can format a location differently ("Austin" or "Austin, TX"), which changes the totals.
- **Heuristic outlook.** The thresholds are my own and not validated. Postings show demand, not candidate supply.
- **Number check.** It rejects figures that are not in the computed results, but cannot catch a real figure used in the wrong sentence.
- **Model availability.** I hit unavailable-model errors during testing, so there are retries, a fallback model and a template.

## What's next

- Use a source with full job descriptions, such as Joveo's own job feeds.
- Fix location formatting in code and check the volume estimate against later result pages.
- Add candidate-supply signals, such as application rates.
- Persist state with a database checkpointer and remember preferences such as currency.
- Arrange an Adzuna licence before any commercial use, which requires one after a 14-day trial.
