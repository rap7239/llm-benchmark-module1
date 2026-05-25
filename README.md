# LLM Benchmark — Module 1: Baseline or Bust

A reproducible benchmark harness for measuring LLM latency, throughput,
and cost across models and prompt types. Built as part of the Coursera
course **Benchmark & Optimize LLM App Performance**.

---

## What Was Benchmarked

**Dataset:** `support_chat_eval_v1` — 15 real customer-support prompts
covering order status, billing, authentication, cancellation, and
technical issues. Prompts range from 6 to 14 words, representing
typical short-form support traffic.

**Models compared:**

| Model | Provider | Tier |
|---|---|---|
| `gpt-4o-mini` | OpenAI | Baseline |
| `gpt-5.4-nano` | OpenAI | Variant |

**Run conditions:**
- `temperature = 0` (deterministic, reproducible)
- Non-streaming calls (TTFT approximated as total latency)
- Sequential execution (concurrency = 1)
- 15 prompts × 2 models = 30 total calls

---

## Latency Metrics Captured

Every call records the following fields:

| Field | Description |
|---|---|
| `ttft_ms` | Time to first token (ms) — approximated as total_ms for non-streaming |
| `total_ms` | End-to-end wall clock time (ms) |
| `input_tokens` | Prompt token count (from API usage object) |
| `output_tokens` | Completion token count (from API usage object) |
| `tokens_per_sec` | Throughput — output_tokens / (total_ms / 1000) |
| `cost_per_task` | Estimated USD cost per call |

---

## Results — p50 / p95 / p99

### gpt-4o-mini (baseline)

| Metric | p50 | p95 | p99 |
|---|---|---|---|
| Total latency | 743 ms | 4,505 ms | 5,090 ms |
| TTFT | 743 ms | 4,505 ms | 5,090 ms |
| p95/p50 ratio | — | 6.06× | — |
| Avg tokens/sec | 112.3 | — | — |
| Avg cost/task | $0.000072 | — | — |

### gpt-5.4-nano (variant)

| Metric | p50 | p95 | p99 |
|---|---|---|---|
| Total latency | 813 ms | 5,264 ms | 5,700 ms |
| TTFT | 813 ms | 5,264 ms | 5,700 ms |
| p95/p50 ratio | — | 6.48× | — |
| Avg tokens/sec | 91.4 | — | — |
| Avg cost/task | $0.000070 | — | — |

### Head-to-Head

| Category | Winner | Delta |
|---|---|---|
| TTFT p95 | `gpt-4o-mini` | −759 ms (−14%) |
| Total latency p95 | `gpt-4o-mini` | −759 ms (−14%) |
| Cost per task | `gpt-5.4-nano` | −$0.000002 (−3%) |

---

## Chart

![Latency comparison chart](charts/latency_comparison.png)

Four panels:
1. **Total latency per prompt** — side-by-side bars for each of the 15 prompts
2. **Latency percentiles** — p50/p95/p99 grouped comparison
3. **Output tokens vs latency** — scatter with trend line showing the verbosity correlation
4. **Cost per task** — per-prompt cost in µUSD

---

## What We Learned

### 1. Output length is the primary latency driver

The three slowest calls across both models were all open-ended
troubleshooting prompts that generated 160–199 output tokens. The
correlation is clear in panel 3 of the chart — latency scales with
output length, not input length (all inputs were 6–14 words).

**Hypothesis:** Setting `max_tokens=120` for support chat and adding a
"be concise" instruction to the system prompt could reduce p95 latency
by an estimated 30–40%.

### 2. The p95/p50 gap is the real story

Both models show a large spread between median and tail latency:

- `gpt-4o-mini`: p50=743 ms, p95=4,505 ms → **6.06× ratio**
- `gpt-5.4-nano`: p50=813 ms, p95=5,264 ms → **6.48× ratio**

This means the typical user experience (p50) is fast and acceptable, but
1-in-20 users waits 6× longer. In production that is your support team's
most frustrated users.

### 3. "Cheaper" does not always mean cheaper per task

`gpt-5.4-nano` is lower-priced per 1K tokens but loses on p95 latency
by 759 ms. If the model requires retries or produces more verbose output
at scale, the effective cost per task can exceed the "cheaper" model's
advertised price. Always measure effective cost with real traffic, not
brochure prices.

### 4. Prompt 15 is your regression canary

"My payment keeps failing—what can I try?" was the slowest prompt for
both models (5,236 ms and 5,031 ms respectively) due to generating
~199 output tokens of troubleshooting steps. This prompt should live
permanently in your test set as the regression sentinel — any future
model change that makes it slower is a red flag.

---

## Repo Structure

```
llm-benchmark-module1/
├── datasets/
│   ├── support_chat_eval_v1.jsonl   ← evaluation dataset (15 prompts)
│   └── support_chat_eval_v1.csv     ← same dataset, CSV format
├── runs/
│   └── results_combined.csv         ← combined results: both models
├── charts/
│   └── latency_comparison.png       ← 4-panel comparison chart
├── scripts/
│   ├── run_eval.py                  ← benchmark harness (run this)
│   └── analyze_and_chart.py         ← analysis + chart generator
├── .env.example                     ← API key template
├── requirements.txt                 ← Python dependencies
└── README.md
```

---

## Quick Start

```bash
# 1. Clone and set up environment
git clone https://github.com/YOUR_USERNAME/llm-benchmark-module1
cd llm-benchmark-module1
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY

# 3. Run the baseline benchmark
python scripts/run_eval.py \
  --dataset datasets/support_chat_eval_v1.jsonl \
  --model gpt-4o-mini \
  --variant baseline

# 4. Run the variant
python scripts/run_eval.py \
  --dataset datasets/support_chat_eval_v1.jsonl \
  --model gpt-5.4-nano \
  --variant gpt54nano

# 5. Analyze and generate chart
python scripts/analyze_and_chart.py
```

---

## Requirements

```
openai>=1.0.0
pandas>=2.0.0
matplotlib>=3.7.0
numpy>=1.24.0
```

Install: `pip install -r requirements.txt`

---

## Reproducing These Results

All runs used:
- `temperature=0` for determinism
- No streaming (non-streaming API call)
- Sequential execution (one request at a time)
- System prompt: `"You are a helpful customer support assistant."`

Results will vary by network conditions, provider load, and time of day.
Running 3× and taking the median is recommended for stable baselines.

---

## Next Steps (Module 2)

- Add retry logic with exponential backoff + jitter
- Implement two-tier response cache (memory + Redis)
- Add circuit breaker with centralized state
- Token budget pre-flight with trim policy
- Gateway service wrapping all LLM calls

---

*Course: Benchmark & Optimize LLM App Performance — Coursera*
