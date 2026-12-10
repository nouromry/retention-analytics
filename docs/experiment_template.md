# Experiment brief

_Copy this file, fill in every line before the test starts, and don't change sections 1-6 once it
has started. Tools: `analysis/experiments.py` (sample size, z-test, Bayesian check, guardrail).
A worked example: the coupon test in [`findings_decisions.md`](findings_decisions.md)._

## 1. Decision

- **What will we decide with this test?** (e.g. "send a second-purchase coupon to all new customers")
- **Who decides, and by when?**
- **What happens if we don't test?** (the default decision, and what it costs if it is wrong)

## 2. Hypothesis

- **Change:** what the treatment group gets that the control group doesn't.
- **Expected effect:** on which metric, in which direction, roughly how big, and why we think so.

## 3. Metrics

| | Metric | Definition (table / column) | When it is known |
|---|---|---|---|
| **Primary** | | | |
| **Guardrail** | | must not fall by more than ... | |
| Secondary (optional, not used for the decision) | | | |

## 4. Population and assignment

- **Who is eligible:**
- **Unit of randomization:** (customer, not order: one person must always see the same version)
- **Split:** 50 / 50 unless there is a reason
- **Exclusions decided in advance:**

## 5. Sample size and duration

- **Base rate of the primary metric:** ... (from: ...)
- **Smallest effect worth detecting (MDE):** ... (relative) — why this size: ...
- **Alpha / power:** 5% two-sided / 80%
- **Customers per arm:** `experiments.n_per_arm(base_rate, mde)` = ...
- **Eligible customers per month:** ...
- **Enrolment:** ... months; **follow-up** before the metric is known: ...; **total:** ...

## 6. Decision rule (written before the data comes in)

- **Launch if:** the lower end of the 95% interval of the uplift is above ... (e.g. the break-even
  uplift, so that the change pays for itself), **and** the guardrail passes.
- **Stop early only if:** ... (otherwise: one analysis at the end; looking every week raises the
  false-positive rate, see `experiments.peeking_simulation`)
- **If the result is unclear:** ...

## 7. Result (filled in after the test)

| | Control | Treatment |
|---|---|---|
| Customers | | |
| Primary metric | | |
| Guardrail metric | | |

- **Uplift:** absolute ... (95% CI ...), relative ... (95% CI ...), p = ...
- **Bayesian:** chance the treatment is better ...; chance it beats the launch threshold ...
- **Guardrail:** pass / fail / inconclusive
- **Decision:** launch / don't launch / ..., because ...
- **What surprised us, and what to test next:**
