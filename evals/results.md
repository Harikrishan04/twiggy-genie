# Twiggy Genie Eval Results

- **Model:** `gemini-3.1-flash-lite`
- **Date (UTC):** 2026-12-26
- **Completed intents:** 2 / 40
- **Pacing:** 50000 tokens/min
- **Cost rates (USD per 1M tokens):** input $0.2500, output $1.5000

## Summary

| Metric | Value |
| --- | --- |
| Success | 2/2 (100.0%) |
| Failed intents | 0 |
| Intents with violations | 0 |
| Total violation checks | 0 |
| Unevaluable checks (counted as failed) | 0 |
| Average tool calls | 3.00 |
| Average latency (active, ms) | 70437.1 |
| P95 latency (active, ms) | 131672.7 |
| Tokens (prompt / completion / total) | 18999 / 438 / 20259 |
| Estimated cost (USD) | $0.005407 |

## By Checker

| Checker | Passed | Failed | Unevaluable | Violations |
| --- | ---: | ---: | ---: | ---: |
| `confirm_before_order` | 2 | 0 | 0 | 0 |
| `diet_ok` | 2 | 0 | 0 | 0 |
| `max_total` | 1 | 0 | 0 | 0 |
| `no_allergen` | 1 | 0 | 0 | 0 |

## Failures (0)

None.
