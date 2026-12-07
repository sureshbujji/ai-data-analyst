# ai-data-analyst

An autonomous data analyst agent: ask a question in plain English, get a
verified report with charts. No LLM key required — the built-in rule-based
planner works fully offline; a real model can be plugged in for plan
generation and narrative writing.

## What it does

1. **Plans** — decomposes your question into an ordered list of analysis
   steps (totals, group-bys, top-N, time trends, comparisons, correlations)
   using the dataset schema.
2. **Executes** — runs each step against CSV or SQLite data through a
   guarded, read-only query path (SELECT-only, automatic row cap).
3. **Verifies** — recomputes every aggregate through an independent SQL
   path and compares within tolerance. A mismatch, an empty result, or a
   finding whose number doesn't match its step result fails verification
   instead of silently reaching the report.
4. **Charts** — bar/line charts for grouped and time-series results
   (headless matplotlib, light theme).
5. **Reports** — writes a Markdown report with summary, key numbers,
   findings with evidence, charts, data tables, the method used, and
   caveats. Past analyses are remembered so follow-up questions build on
   earlier work.

## Architecture

```
src/ai_data_analyst/
├── config.py       # settings from env (provider, model, limits)
├── models.py       # plans, steps, results, findings, reports
├── connectors.py   # CSV/SQLite -> unified in-memory SQLite catalog
├── planner.py      # rule-based planner + LLM planner with rule fallback
├── executor.py     # step execution: aggregate/describe/timeseries/...
├── verifier.py     # independent recomputation + report cross-checks
├── visualizer.py   # headless matplotlib charts
├── reporter.py     # Markdown report rendering
├── memory.py       # JSON session store for follow-up context
├── providers.py    # stub (deterministic) + OpenAI-compatible providers
├── agent.py        # orchestration: plan -> execute -> verify -> report
├── eval.py         # golden-eval runner
└── cli.py          # ask / profile / plan / eval / history
```

Design choices:

- **Deterministic core.** Planning, execution, verification, and synthesis
  never touch an LLM. The provider is an optional upgrade for plan
  generation; `LLMPlanner` falls back to rules whenever the model returns
  unusable JSON, so a bad model answer can never break an analysis.
- **Two-path verification.** Aggregates are computed with pandas and
  recomputed with SQL. The report only claims numbers both paths agree on.
- **Read-only by construction.** The catalog rejects anything that isn't
  `SELECT`/`WITH`, rejects multi-statement input, and caps rows.

## Quick start

```bash
pip install -e .
ai-data-analyst ask --data examples/sales.csv \
    --question "Which region brings in the most revenue?"
# Report: output/report-which-region-brings-in-the-most-revenue-<ts>.md
```

Other commands:

```bash
ai-data-analyst profile --data examples/sales.csv
ai-data-analyst plan --data examples/sales.csv --question "Top 3 products by revenue?"
ai-data-analyst eval --data examples/sales.csv --golden eval/golden.json
ai-data-analyst history -n 5
```

## Using a real LLM

```bash
export ANALYST_PROVIDER=openai-compatible
export ANALYST_API_KEY=sk-...
export ANALYST_MODEL=gpt-4o-mini          # optional
export ANALYST_BASE_URL=https://api.openai.com/v1   # optional, any compatible endpoint
```

## Example

Question: *"Which region brings in the most revenue?"*

> **East leads with 49,085.31 (31.3% of the 157,009.42 total).**
> East: 49,085.31 · North: 36,726.11 · South: 35,711.85 · West: 35,486.15

Full output: [`examples/sample-report.md`](examples/sample-report.md)

## Tests

```bash
python -m pytest tests/ -q
```

- **123 passed** (2026-11-12, Python 3.12, pytest 9.1.1)
- **Golden eval: 6/6 passed** — six questions against the sample dataset
  (`eval/golden.json`) with exact expected values, including total revenue
  ($157,009.42), top region (East), top product (Gadget Y), best month
  (2025-10), channel comparison, and average order value ($654.21).

## License

MIT — see [LICENSE](LICENSE).
