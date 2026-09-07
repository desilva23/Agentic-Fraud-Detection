# Agentic Fraud Detection

A retail fraud and return-abuse detection system built around one idea: **a purchase is judged three separate times — at checkout, at the return counter, and by an analyst reviewing the account — and each of those moments is entitled to different information.** Trying to answer all three questions at the till is what makes naive fraud systems miss the fraud that only reveals itself later.

Built end to end on open source (pandas, XGBoost, scikit-learn, networkx, LangGraph) with two LLM agents (Groq-hosted) for investigator case notes and alert routing, a Streamlit console for analysts, and real Slack/Jira/email integration behind a dry-run-by-default safety gate.

**[Architecture diagram →](https://claude.ai/code/artifact/6ae0f9e3-c284-4ab7-b0a3-f574eeb57525)**

---

## Why three decision surfaces

| Surface | Asks | Knows | Vocabulary |
|---|---|---|---|
| **Checkout** | Let this purchase through? | Only the customer's *past* — causal, real-time | `BLOCK` / `MANUAL_REVIEW` / `MONITOR` / `APPROVE` |
| **Return counter** | Pay out this refund? | Everything checkout had, plus how long the item was kept and the reason given | `DENY_REFUND` / `MANUAL_INSPECTION` / `REFUND_WITH_FLAG` / `APPROVE_REFUND` |
| **Account review** | What should we do about this person? | The *settled* state — every transaction scored, every entity's final degree, the full return history | `SUSPEND_ACCOUNT` / `INVESTIGATE_RING` / `RESTRICT_RETURNS` / `INVESTIGATE_ACCOUNT` / `WATCHLIST` / `NO_ACTION` |

Return abuse is the case that makes this necessary: an abused purchase looks completely ordinary at checkout — the abuse happens weeks later, at the return. Checkout catches ~19% of it by design; the return counter catches ~85% of what checkout misses, because it knows something checkout structurally cannot.

## Architecture

```
BUILD (offline, in order)
  raw data ──▶ entity graph ──▶ features ──▶ 4 models & normalisation scales

SERVE (per event)
  transaction_id / return_id ──▶ orchestrator ──▶ checkout or return workflow
                                        │
                                        ▼
                              transaction risk · customer rollup · decision
                                        │
                                        ▼
                            routing agent (LLM, bounded by a policy floor)
                                        │
                                        ▼
                          Slack · Jira (per investigation type) · email (per team)
```

- **Detection is transaction-first.** Every scored artifact is one row per transaction (or per return) — not per customer. A customer collapsed to a single score hides the ~37% of customers whose behaviour is genuinely mixed, which is the normal case for real fraud.
- **Every feature is causal.** Entity concentration, prior returns, prior purchases, velocity windows — all computed strictly from what had already happened when the thing they describe occurred. Verified by a dedicated test suite (`tests/test_causality.py`), not just by inspection; a full lookahead audit once inflated checkout recall by ~24 points before this was caught.
- **The account layer takes the worst typology, not the average.** Three typology scores (transactional fraud, return abuse, fraud ring) are scored separately; a customer's account action is driven by whichever is worst. Averaging them once buried a return-abuse signal that separates cleanly on its own (91% recall / 0.6% false positives) down to unusable levels.
- **The routing agent has a hard floor.** An LLM decides which channels a case reaches, but only in the middle band. Anything the policy rates `CRITICAL` is dispatched *before* the model is asked, and a malformed or failed response falls back to the standing rules table — never to silence. This was tightened after a live test showed a small local model silencing a well-validated return-abuse case 3 times out of 4.
- **Delivery is opt-in twice over.** A channel only sends when it is fully configured *and* `FRAUD_ALERTS_DRY_RUN` is the literal string `"false"`. Every other state — unconfigured, dry run, any other value — returns exactly what *would* have been sent without sending it.

## Repository layout

```
data generation/          synthetic dataset — seeded, reproducible, 2% fraud base rate
graph/                    entity graph — point-in-time AND settled concentration
feature engineering/      causal features for both checkout and the return counter
ml/                       XGBoost, Isolation Forest, return-abuse model (temporal split)
risk/                     batch risk aggregation (shares weights with the serving path)
agents/                   per-model scoring agents, decision logic, customer rollup,
                           the two LLM agents (case notes, routing), the Groq client
langgraph_workflow/       checkout workflow (LangGraph state graph)
orchestrator/             the second orchestrator — routing policy, dispatch, case builder
integrations/             Slack / Jira / email notifiers, markdown → per-channel formatting
ui/                       Streamlit analyst console
tests/                    99 tests — causality, contracts, decisions, routing, integrations,
                           markdown formatting, UI safety gating
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in credentials; everything defaults to safe/inert
```

`.env` controls delivery (`FRAUD_ALERTS_DRY_RUN`), the routing agent (`ROUTING_AGENT_ENABLED`, `GROQ_API_KEY`, `GROQ_MODEL`), and per-channel credentials for Slack, Jira, and email. Nothing sends anywhere until you deliberately configure a channel *and* flip dry run off.

### Rebuilding the pipeline

Runs in dependency order — the graph module owns entity concentration, which feature engineering reuses:

```bash
python "data generation/synthetic_data_generator.py"
python graph/graph_analytics.py
python "feature engineering/feature_engineering.py"
python "feature engineering/return_features.py"
python ml/xgboost_model.py
python ml/isolation_forest.py
python ml/return_model.py
python risk/risk_aggregator.py
```

Fully deterministic — reruns produce byte-identical output.

### Running it

```bash
python main.py                 # score one transaction end to end
python main_return.py          # score one return end to end
python main_orchestrator.py    # transaction/return → orchestrator → routing decision
streamlit run ui/app.py        # analyst console
```

### Tests

```bash
pytest tests/ -q
```

## What it catches

Measured on 60,594 seeded transactions at a realistic 2.0% fraud base rate — not the 20% a naive synthetic dataset would produce, which flatters precision far past what a real deployment would see.

| Typology | Recall @ risk ≥ 60 |
|---|---|
| Fraud ring | 97.0% |
| High value | 77.5% |
| Velocity | 74.3% |
| Return abuse (checkout) | 18.9% — by design; see below |
| **Overall (checkout)** | **62.5%** at 98.4% precision, 0.02% false-positive rate |
| Return abuse (return counter) | 87.7% held for review, catching 84.7% of what checkout missed |

## Known gaps

Stated plainly rather than left implicit:

- **No continuous learning.** No feedback loop from analyst decisions back into retraining, no drift monitoring. The one requirement from the original brief with nothing built against it.
- **Not a live scoring service.** Serving looks up precomputed feature rows by ID; it cannot score a transaction that hasn't already been through the offline pipeline. Real-time feature computation (velocity windows, entity concentration) would be the next major piece of work.
- **Synthetic data, not production data.** Realistic on the axes that were deliberately engineered — base rate, entity pool sizing, time-of-day structure, coordinated ring behaviour, overlapping (not disjoint) return-timing distributions — but still synthetic. Fraud patterns are fixed across the sampled year rather than evolving, which is part of why there's little drift for continuous learning to chase.

---

Built with [Claude Code](https://claude.com/claude-code).
