# LLM Coding Benchmark

**Version:** v0.2.0

A simple script for benchmarking and comparing the coding ability of large language models (LLMs).

Sends coding tasks to any OpenAI-compatible API, executes the returned code against a hidden test harness, and produces a numeric score. Results are saved as JSON and two runs can be compared side by side.

No third-party dependencies — Python stdlib only.

> **Scope:** This benchmark tests coding ability specifically — algorithm design, bug detection, optimisation, and OOP patterns. It is not a measure of general reasoning, instruction following, or knowledge recall.

---

## Requirements

- Python 3.8+
- Any OpenAI-compatible API endpoint

Compatible backends include:

| Backend | Default endpoint |
|---------|-----------------|
| [llama.cpp](https://github.com/ggerganov/llama.cpp) (`llama-server`) | `http://127.0.0.1:8080/v1` |
| [Ollama](https://ollama.com) | `http://127.0.0.1:11434/v1` |
| [LM Studio](https://lmstudio.ai) | `http://127.0.0.1:1234/v1` |
| [vLLM](https://github.com/vllm-project/vllm) | `http://127.0.0.1:8000/v1` |
| OpenAI API | `https://api.openai.com/v1` |

---

## Usage

### Linux / macOS

```bash
python3 benchmark.py --label mymodel
```

### Windows

```bat
python benchmark.py --label mymodel
```

Results are saved to `results_mymodel.json`.

### Custom API endpoint

```bash
python3 benchmark.py --label mymodel --api http://127.0.0.1:11434/v1
```

### Compare two runs

```bash
python3 benchmark.py --compare results_a.json results_b.json
```

---

## Tasks (125 pts total)

| # | Task | Points | What it measures |
|---|------|--------|-----------------|
| 1 | LRU Cache | 25 | Data structures, O(1) constraints, thread safety |
| 2 | Bug Detection & Fix | 20 | Code reading, precision, minimal targeted changes |
| 3 | Performance Optimization | 20 | Algorithmic complexity, O(n) thinking |
| 4 | Config Parser | 20 | Spec-following, edge cases, error handling |
| 5 | Event Bus | 15 | OOP design, contract precision, exception isolation |
| 6 | LFU Cache | 25 | Multi-step reasoning — frequency + recency tie-breaking, several interacting invariants that are easy to get subtly wrong |

---

## Scoring

- **Full pass:** full points
- **Syntax error:** 0 points
- **Partial:** `round(weight * passed_groups / total_groups)` — only awarded when the failure is a genuine `AssertionError`; any other exception (or empty/truncated output, or a timeout) scores 0, since nothing downstream of the crash was verified
- **Timeout:** 0 points (10s execution limit per task, 1200s LLM response timeout — generous on purpose so reasoning/"thinking" models aren't cut off mid-thought)
- Results are saved incrementally after every task, so an interrupted run still leaves usable partial results

---

## Output format

Each run produces `results_{label}.json`:

```json
{
  "label": "mymodel",
  "timestamp": "2026-05-20T23:42:00",
  "api": "http://127.0.0.1:8080/v1",
  "model_requested": "default",
  "model_reported": "qwen3.6-27b-abliterated-Q4_K_M.gguf",
  "total_score": 118,
  "max_score": 125,
  "avg_elapsed_s": 18.4,
  "tasks": [
    {
      "id": "lru_cache",
      "name": "Task 1 — LRU Cache Implementation",
      "score": { "score": 25, "max": 25, "breakdown": "all tests passed" },
      "elapsed_s": 22.1,
      "syntax_ok": true,
      "run": { "passed": true, "stdout": "ALL PASSED", "stderr": "", "returncode": 0 },
      "code": "...",
      "response": "..."
    }
  ]
}
```

---

## Notes

- The model specified by `--model` in the API payload defaults to `"default"`. If your backend requires an exact model name, pass it via `--model`:
  ```bash
  python3 benchmark.py --label mymodel --model "llama3.2:latest"
  ```
- Each result file records both `model_requested` (your `--model` value) and `model_reported` (the `model` field the API echoed back). Backends that ignore the requested model and always report the actual loaded weights file make `model_reported` the reliable one to check.
- Result JSON files are gitignored by default (they contain full model responses and can be large).
