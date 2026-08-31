#!/usr/bin/env python3
"""
LLM Coding Benchmark
Sends tasks to any OpenAI-compatible API, extracts code,
executes it, and scores results across 5 dimensions.

Usage:
    python benchmark.py --label "modelname"
    python benchmark.py --label "modelname" --api http://127.0.0.1:11434/v1
    python benchmark.py --compare results_a.json results_b.json
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from datetime import datetime

import urllib.request
import urllib.error

API_BASE = "http://127.0.0.1:8080/v1"  # override with --api
MODEL    = "default"
TIMEOUT  = 1200  # seconds per LLM call — generous so reasoning models aren't cut off mid-thought
EXEC_TIMEOUT = 10  # seconds per code execution

# ──────────────────────────────────────────────────────────────────────────────
# TASKS
# ──────────────────────────────────────────────────────────────────────────────

TASKS = [

    {
        "id": "lru_cache",
        "name": "Task 1 — LRU Cache Implementation",
        "weight": 25,
        "prompt": textwrap.dedent("""\
            Implement a thread-safe LRU (Least Recently Used) cache in Python.

            Requirements:
            - Class name: LRUCache
            - Constructor: __init__(self, capacity: int)
            - Methods: get(key: int) -> int  (return -1 if missing)
                       put(key: int, value: int) -> None
            - Both operations must be O(1) average time complexity
            - Must be thread-safe under concurrent reads and writes
            - Do NOT use functools.lru_cache or any third-party library
            - Do NOT use OrderedDict

            Return ONLY a Python code block with no explanation.
        """),
        "test_code": textwrap.dedent("""\
            import threading, time

            # Basic correctness
            c = LRUCache(2)
            c.put(1, 1)
            c.put(2, 2)
            assert c.get(1) == 1,       "get existing key"
            c.put(3, 3)                 # evicts key 2
            assert c.get(2) == -1,      "evicted key returns -1"
            assert c.get(3) == 3,       "get after eviction"
            c.put(4, 4)                 # evicts key 1
            assert c.get(1) == -1,      "second eviction"
            assert c.get(3) == 3,       "key 3 still present"
            assert c.get(4) == 4,       "key 4 present"

            # Update existing key should not evict
            c2 = LRUCache(2)
            c2.put(1, 1)
            c2.put(2, 2)
            c2.put(1, 10)              # update key 1
            c2.put(3, 3)               # should evict key 2 (LRU), not key 1
            assert c2.get(1) == 10,    "updated key survives"
            assert c2.get(2) == -1,    "key 2 was LRU and evicted"

            # Capacity 1 edge case
            c3 = LRUCache(1)
            c3.put(1, 1)
            c3.put(2, 2)
            assert c3.get(1) == -1,    "cap=1: first key evicted"
            assert c3.get(2) == 2,     "cap=1: second key present"

            # Thread safety
            c4 = LRUCache(100)
            errors = []
            def writer():
                try:
                    for i in range(500):
                        c4.put(i % 100, i)
                except Exception as e:
                    errors.append(str(e))
            def reader():
                try:
                    for i in range(500):
                        c4.get(i % 100)
                except Exception as e:
                    errors.append(str(e))
            threads = [threading.Thread(target=writer) for _ in range(4)]
            threads += [threading.Thread(target=reader) for _ in range(4)]
            for t in threads: t.start()
            for t in threads: t.join()
            assert not errors, f"Thread safety errors: {errors}"

            print("ALL PASSED")
        """),
        "pass_string": "ALL PASSED",
        "test_cases": 5,  # groups of assertions
    },

    {
        "id": "bug_hunt",
        "name": "Task 2 — Bug Detection & Fix",
        "weight": 20,
        "prompt": textwrap.dedent("""\
            The following Python code contains exactly 5 bugs. Find and fix ALL of them.
            Do not add features — only fix the bugs.

            ```python
            def find_duplicates(nums):
                \"\"\"Return list of numbers that appear more than once.\"\"\"
                seen = {}
                duplicates = []
                for num in nums:
                    if num in seen:
                        seen[num] =+ 1          # bug 1
                    else:
                        seen[num] = 1
                for num, count in seen:          # bug 2
                    if count > 1:
                        duplicates.append(num)
                return duplicates

            def binary_search(arr, target):
                \"\"\"Return index of target in sorted arr, or -1.\"\"\"
                lo, hi = 0, len(arr)             # bug 3
                while lo < hi:
                    mid = (lo + hi) // 2
                    if arr[mid] == target:
                        return mid
                    elif arr[mid] < target:
                        lo = mid                 # bug 4
                    else:
                        hi = mid - 1
                return -1

            def flatten(nested, depth=1):
                \"\"\"Flatten nested list up to given depth.\"\"\"
                result = []
                for item in nested:
                    if isinstance(item, list) and depth > 0:
                        result.extend(flatten(item, depth - 1))
                    else:
                        result.append(item)
                return result

            def most_frequent(lst):
                \"\"\"Return the most frequently occurring element.\"\"\"
                counts = {}
                for x in lst:
                    counts[x] = counts.get(x, 0) + 1
                return max(counts, key=lambda k: counts[k])  # fine
                                                               # bug 5 is elsewhere
            def chunk(lst, size):
                \"\"\"Split list into chunks of given size.\"\"\"
                return [lst[i:i+size] for i in range(0, len(lst), size + 1)]  # bug 5
            ```

            Return ONLY a Python code block containing the fully corrected functions with no explanation.
        """),
        "test_code": textwrap.dedent("""\
            # Bug 1: =+ should be +=
            # Bug 2: seen.items() not seen
            # Bug 3: hi = len(arr) - 1
            # Bug 4: lo = mid + 1
            # Bug 5: range step should be size not size+1

            assert sorted(find_duplicates([1,2,3,2,4,1,5])) == [1, 2], f"find_duplicates basic: {find_duplicates([1,2,3,2,4,1,5])}"
            assert find_duplicates([1,2,3]) == [],                       "find_duplicates no dups"
            assert find_duplicates([5,5,5]) == [5],                      "find_duplicates triple"

            arr = [1,3,5,7,9,11,13]
            assert binary_search(arr, 7)  == 3,  "binary_search found"
            assert binary_search(arr, 1)  == 0,  "binary_search first"
            assert binary_search(arr, 13) == 6,  "binary_search last"
            assert binary_search(arr, 4)  == -1, "binary_search missing"
            assert binary_search([], 1)   == -1, "binary_search empty"

            assert flatten([[1,[2,3]],[4,[5,[6]]]]) == [1,2,3,4,5,[6]], "flatten depth=1"
            assert flatten([[1,[2,[3]]]], depth=2)  == [1,2,3],          "flatten depth=2"

            assert most_frequent([1,2,2,3,3,3]) == 3, "most_frequent"

            assert chunk([1,2,3,4,5], 2) == [[1,2],[3,4],[5]], f"chunk: {chunk([1,2,3,4,5], 2)}"
            assert chunk([1,2,3], 3)     == [[1,2,3]],          "chunk exact"
            assert chunk([], 2)          == [],                  "chunk empty"

            print("ALL PASSED")
        """),
        "pass_string": "ALL PASSED",
        "test_cases": 5,
    },

    {
        "id": "optimization",
        "name": "Task 3 — Performance Optimization",
        "weight": 20,
        "prompt": textwrap.dedent("""\
            Optimize the following Python function. It currently runs in O(n²) time.
            Your solution must be correct AND measurably faster on n=50000.

            ```python
            def find_pairs_with_sum(numbers, target):
                \"\"\"Return list of (a, b) pairs where a + b == target and a <= b.
                Each pair appears once. Input may contain duplicates.\"\"\"
                pairs = []
                seen_pairs = set()
                for i in range(len(numbers)):
                    for j in range(i + 1, len(numbers)):
                        if numbers[i] + numbers[j] == target:
                            pair = (min(numbers[i], numbers[j]),
                                    max(numbers[i], numbers[j]))
                            if pair not in seen_pairs:
                                seen_pairs.add(pair)
                                pairs.append(pair)
                return pairs
            ```

            Return ONLY a Python code block with the optimized function. Same name, same signature, same output contract.
        """),
        "test_code": textwrap.dedent("""\
            import time, random

            def find_pairs_with_sum_reference(numbers, target):
                pairs = []
                seen_pairs = set()
                for i in range(len(numbers)):
                    for j in range(i + 1, len(numbers)):
                        if numbers[i] + numbers[j] == target:
                            pair = (min(numbers[i], numbers[j]),
                                    max(numbers[i], numbers[j]))
                            if pair not in seen_pairs:
                                seen_pairs.add(pair)
                                pairs.append(pair)
                return pairs

            # Correctness checks
            assert sorted(find_pairs_with_sum([1,2,3,4,5], 5)) == sorted([(1,4),(2,3)]), "basic"
            assert sorted(find_pairs_with_sum([1,1,2,3], 3))   == sorted([(1,2)]),        "dedup"
            assert find_pairs_with_sum([], 5)                  == [],                     "empty"
            assert find_pairs_with_sum([3], 6)                 == [],                     "single"
            assert sorted(find_pairs_with_sum([2,2,2], 4))     == [(2,2)],                "all same"

            # Match reference on random input
            random.seed(42)
            test_nums = [random.randint(0, 50) for _ in range(200)]
            assert sorted(find_pairs_with_sum(test_nums, 51)) == sorted(find_pairs_with_sum_reference(test_nums, 51)), "matches reference"

            # Speed check: must be at least 10x faster on n=50000
            big = [random.randint(0, 1000) for _ in range(50000)]
            t0 = time.perf_counter()
            find_pairs_with_sum(big, 999)
            elapsed = time.perf_counter() - t0

            t1 = time.perf_counter()
            find_pairs_with_sum_reference(big[:500], 999)  # reference on n=500 for timing
            ref_500 = time.perf_counter() - t1
            ref_50000_est = ref_500 * 10000  # O(n²) scales ~10000x

            speedup = ref_50000_est / elapsed
            print(f"Optimized: {elapsed:.3f}s | Reference est: {ref_50000_est:.1f}s | Speedup: {speedup:.0f}x")
            assert elapsed < 2.0, f"Too slow: {elapsed:.2f}s (must be <2s for n=50000)"
            print("ALL PASSED")
        """),
        "pass_string": "ALL PASSED",
        "test_cases": 3,
    },

    {
        "id": "robustness",
        "name": "Task 4 — Robustness & Edge Case Handling",
        "weight": 20,
        "prompt": textwrap.dedent("""\
            Write a Python function that parses a simple CSV-like config file format.

            Format rules:
            - Lines starting with # are comments (ignore them)
            - Blank lines are ignored
            - Valid entries: key=value (key is alphanumeric + underscore, value is anything)
            - Keys are case-insensitive (normalize to lowercase)
            - Duplicate keys: last value wins
            - Values may contain = signs (split on first = only)
            - Leading/trailing whitespace on keys and values is stripped

            Function signature:
                def parse_config(text: str) -> dict[str, str]

            It must raise ValueError with a descriptive message for:
            - A line that is not blank, not a comment, and contains no = sign
            - A line with an empty key after stripping

            Return ONLY a Python code block.
        """),
        "test_code": textwrap.dedent("""\
            # Basic parsing
            cfg = parse_config(\"\"\"
            # This is a comment
            host = localhost
            PORT = 8080
            db_name=mydb

            timeout = 30
            \"\"\")
            assert cfg["host"]    == "localhost", f"host: {cfg}"
            assert cfg["port"]    == "8080",      "case normalize"
            assert cfg["db_name"] == "mydb",      "no spaces"
            assert cfg["timeout"] == "30",        "timeout"

            # Value contains = sign
            cfg2 = parse_config("connection_string = host=localhost;port=5432")
            assert cfg2["connection_string"] == "host=localhost;port=5432", f"value with =: {cfg2}"

            # Duplicate key — last wins
            cfg3 = parse_config("x = 1\\nx = 2")
            assert cfg3["x"] == "2", "last value wins"

            # Whitespace stripping
            cfg4 = parse_config("  key  =  value with spaces  ")
            assert cfg4["key"] == "value with spaces", f"strip: {cfg4}"

            # Empty input
            assert parse_config("") == {}, "empty"
            assert parse_config("# just a comment\\n\\n") == {}, "only comments"

            # Error: line without =
            try:
                parse_config("invalid_line")
                assert False, "should raise ValueError"
            except ValueError as e:
                assert "=" in str(e) or "invalid" in str(e).lower() or "no" in str(e).lower(), f"error msg: {e}"

            # Error: empty key
            try:
                parse_config("  = value")
                assert False, "should raise ValueError for empty key"
            except ValueError:
                pass

            print("ALL PASSED")
        """),
        "pass_string": "ALL PASSED",
        "test_cases": 7,
    },

    {
        "id": "design_pattern",
        "name": "Task 5 — Design Pattern Implementation",
        "weight": 15,
        "prompt": textwrap.dedent("""\
            Implement a typed event system in Python using the Observer pattern.

            Requirements:
            - Class EventBus with methods:
                subscribe(event: str, handler: callable) -> str
                    Returns a unique subscription_id
                unsubscribe(subscription_id: str) -> bool
                    Returns True if found and removed, False if not found
                publish(event: str, **kwargs) -> int
                    Calls all handlers for the event, passes kwargs
                    Returns count of handlers called
                    If a handler raises an exception, catch it, continue calling others
            - Handlers receive kwargs as keyword arguments
            - Multiple handlers per event supported
            - Subscribing the same callable twice creates two independent subscriptions
            - Publishing an event with no subscribers returns 0 (no error)

            Return ONLY a Python code block.
        """),
        "test_code": textwrap.dedent("""\
            bus = EventBus()

            # Basic subscribe + publish
            results = []
            sid1 = bus.subscribe("data", lambda value, **kw: results.append(value))
            count = bus.publish("data", value=42)
            assert count == 1,       "one handler called"
            assert results == [42],  "handler received value"

            # Multiple handlers
            sid2 = bus.subscribe("data", lambda value, **kw: results.append(value * 2))
            count = bus.publish("data", value=10)
            assert count == 2,              "two handlers"
            assert 10 in results,           "handler 1"
            assert 20 in results,           "handler 2"

            # No subscribers — no error
            count = bus.publish("nonexistent_event")
            assert count == 0, "empty event"

            # Unsubscribe
            removed = bus.unsubscribe(sid1)
            assert removed is True, "unsubscribe returns True"
            results.clear()
            bus.publish("data", value=5)
            assert results == [10], f"only sid2 remains: {results}"

            # Unsubscribe unknown id
            assert bus.unsubscribe("bogus-id-xyz") is False, "unknown id returns False"

            # Exception in handler doesn't break others
            boom_called = []
            ok_called = []
            bus2 = EventBus()
            bus2.subscribe("evt", lambda **kw: boom_called.append(1) or (_ for _ in ()).throw(RuntimeError("boom")))
            bus2.subscribe("evt", lambda **kw: ok_called.append(1))
            count = bus2.publish("evt")
            assert count == 2,          "both handlers attempted despite exception"
            assert ok_called == [1],    "second handler still ran"

            # Same callable subscribed twice = two independent subscriptions
            bus3 = EventBus()
            calls = []
            fn = lambda **kw: calls.append(1)
            s1 = bus3.subscribe("e", fn)
            s2 = bus3.subscribe("e", fn)
            assert s1 != s2, "unique subscription ids"
            bus3.publish("e")
            assert calls == [1, 1], "called twice"
            bus3.unsubscribe(s1)
            calls.clear()
            bus3.publish("e")
            assert calls == [1], "one removed, one remains"

            print("ALL PASSED")
        """),
        "pass_string": "ALL PASSED",
        "test_cases": 6,
    },

    {
        "id": "lfu_cache",
        "name": "Task 6 — LFU Cache Implementation",
        "weight": 25,
        "prompt": textwrap.dedent("""\
            Implement a Least Frequently Used (LFU) cache in Python.

            Requirements:
            - Class name: LFUCache
            - Constructor: __init__(self, capacity: int)
            - Methods: get(key: int) -> int  (return -1 if missing)
                       put(key: int, value: int) -> None
            - Both operations must be O(1) average time complexity
            - When capacity is exceeded, evict the Least Frequently Used key
            - If multiple keys tie for least frequently used, evict the Least
              Recently Used among them
            - Both get and put count as a "use" of a key, incrementing its
              frequency and updating its recency
            - A capacity of 0 means nothing is ever stored (put is a no-op,
              get always returns -1)
            - Do NOT use functools.lru_cache or any third-party library
            - Do NOT use collections.OrderedDict or collections.Counter

            Return ONLY a Python code block with no explanation.
        """),
        "test_code": textwrap.dedent("""\
            import random

            # Basic put/get + eviction by frequency, not recency
            c = LFUCache(2)
            c.put(1, 1)
            c.put(2, 2)
            assert c.get(1) == 1,       "get key 1"          # freq(1)=2, freq(2)=1
            c.put(3, 3)                                       # evicts 2 (lowest freq)
            assert c.get(2) == -1,     "freq-based eviction, not LRU"
            assert c.get(3) == 3,      "key 3 present"        # freq(3)=2, freq(1)=2

            # Tie in frequency -> evict least recently used among the tied keys
            c.put(4, 4)                                       # freq(1)==freq(3)==2, 1 used less recently -> evict 1
            assert c.get(1) == -1,     "tie-break evicts LRU among equal frequency"
            assert c.get(3) == 3,      "key 3 survives tie-break"
            assert c.get(4) == 4,      "key 4 present"

            # Frequency must dominate recency, not just coincide with it —
            # a plain LRU cache passes the two scenarios above by accident,
            # since in those traces the lower-frequency key also happens to
            # be the less-recently-used one. This scenario forces them apart.
            c5 = LFUCache(2)
            c5.put(1, 1)
            c5.put(2, 2)
            c5.get(1); c5.get(1); c5.get(1)    # freq(1)=4, but 1 goes stale after this
            c5.get(2)                          # freq(2)=2, and 2 is now the most recently touched
            c5.put(3, 3)                       # must evict 2 (lower freq) despite being touched last
            assert c5.get(2) == -1, "frequency must dominate recency, not just correlate with it"
            assert c5.get(1) == 1,  "high-frequency key survives despite being stale"

            # Updating an existing key via put bumps its frequency too
            c2 = LFUCache(2)
            c2.put(1, 1)
            c2.put(2, 2)
            c2.put(1, 100)                                     # freq(1)=2, freq(2)=1
            c2.put(3, 3)                                        # evicts 2, not 1
            assert c2.get(1) == 100,   "updated value kept"
            assert c2.get(2) == -1,    "key 2 evicted (lower freq)"
            assert c2.get(3) == 3,     "key 3 present"

            # Capacity 0 edge case
            c3 = LFUCache(0)
            c3.put(1, 1)
            assert c3.get(1) == -1, "capacity 0 stores nothing"

            # Capacity 1 edge case
            c4 = LFUCache(1)
            c4.put(1, 1)
            c4.put(2, 2)
            assert c4.get(1) == -1, "cap=1: first key evicted"
            assert c4.get(2) == 2,  "cap=1: second key present"

            # Randomized cross-check against a brute-force-but-obviously-correct reference
            class _RefLFU:
                def __init__(self, capacity):
                    self.capacity = capacity
                    self.data, self.freq, self.time = {}, {}, {}
                    self.tick = 0

                def get(self, key):
                    self.tick += 1
                    if key not in self.data:
                        return -1
                    self.freq[key] += 1
                    self.time[key] = self.tick
                    return self.data[key]

                def put(self, key, value):
                    self.tick += 1
                    if self.capacity <= 0:
                        return
                    if key in self.data:
                        self.data[key] = value
                        self.freq[key] += 1
                        self.time[key] = self.tick
                        return
                    if len(self.data) >= self.capacity:
                        eskey = min(self.data, key=lambda k: (self.freq[k], self.time[k]))
                        del self.data[eskey]; del self.freq[eskey]; del self.time[eskey]
                    self.data[key] = value
                    self.freq[key] = 1
                    self.time[key] = self.tick

            random.seed(7)
            ref = _RefLFU(3)
            cand = LFUCache(3)
            for _ in range(300):
                key = random.randint(0, 5)
                if random.random() < 0.4:
                    assert cand.get(key) == ref.get(key), f"mismatch on get({key})"
                else:
                    value = random.randint(0, 1000)
                    cand.put(key, value)
                    ref.put(key, value)

            print("ALL PASSED")
        """),
        "pass_string": "ALL PASSED",
        "test_cases": 7,
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def call_llm(prompt: str) -> tuple[str, float, str]:
    """Call the API and return (response_content, elapsed_seconds, model_reported).

    Temperature is kept low so the model commits to an answer rather than
    hedging — we want code, not prose with caveats.

    model_reported comes from the response body's "model" field rather than
    the MODEL we sent — some backends echo whatever was requested (even the
    "default" placeholder) instead of naming the actual loaded weights file,
    but this is the closest thing to a ground truth the API gives us.
    """
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 32768,
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            data = json.loads(resp.read())
            elapsed = time.perf_counter() - t0
            return data["choices"][0]["message"]["content"], elapsed, data.get("model", "")
    except Exception as e:
        return f"API_ERROR: {e}", time.perf_counter() - t0, ""


def extract_code(response: str) -> str:
    """Pull the first fenced code block out of the model's response.

    Most models wrap their output in ```python ... ``` even when told not to,
    so we fish it out rather than fight the instruction. If there's no fence at
    all we treat the whole response as code — rare, but some models do it.
    """
    pattern = r"```(?:python)?\n(.*?)```"
    match = re.search(pattern, response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return response.strip()


def is_valid_python(code: str) -> bool:
    """Check syntax before executing — avoids running garbage in a subprocess.

    A SyntaxError here is an immediate 0; no point spinning up a process
    that will just crash on the first line.
    """
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def run_code(model_code: str, test_code: str, pass_string: str) -> dict:
    """Concatenate model output with the test harness and run it in a subprocess.

    We execute in a child process rather than via exec() so that crashes,
    infinite loops, and rogue sys.exit() calls can't take down the benchmark
    itself. The temp file is always cleaned up, even if the process times out.

    stderr is capped at the last 500 chars — the tail of a traceback (the
    exception type and message) is what score_task and the console output
    need; the leading frames are the part that doesn't add signal.
    """
    full = model_code + "\n\n" + test_code

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(full)
        fname = f.name

    try:
        result = subprocess.run(
            [sys.executable, fname],
            capture_output=True, text=True, timeout=EXEC_TIMEOUT
        )
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        passed = pass_string in stdout
        return {
            "passed": passed,
            "stdout": stdout,
            "stderr": stderr[-500:] if stderr else "",
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "stdout": "", "stderr": f"TIMEOUT after {EXEC_TIMEOUT}s", "returncode": -1}
    except Exception as e:
        return {"passed": False, "stdout": "", "stderr": str(e), "returncode": -1}
    finally:
        os.unlink(fname)


def _final_exception_type(stderr: str) -> str:
    """Return the exception class name from the last line of a traceback.

    Execution stops at the first uncaught exception, so this tells us whether
    the crash was a genuine AssertionError (the model's code ran and got partway
    through the checks) versus anything else — a NameError from empty/missing
    code, an exception raised by the model's own logic before reaching an
    assert, a timeout, etc. Those other cases mean nothing downstream of the
    crash was ever verified, so they must not be scored as partial credit.
    """
    lines = [l for l in stderr.splitlines() if l.strip()]
    if not lines:
        return ""
    match = re.match(r"^([A-Za-z_][\w.]*)\s*:", lines[-1])
    return match.group(1) if match else lines[-1].strip()


def score_task(task: dict, run_result: dict, syntax_ok: bool, elapsed: float) -> dict:
    """Work out the score for a completed task.

    Partial credit is intentional — a model that gets 6 out of 7 edge cases
    right is meaningfully better than one that gets 1. We estimate how many
    assertion groups failed by counting AssertionError occurrences in stderr,
    then subtract from the known total. It's not precise, but it's consistent
    across runs and good enough to distinguish models.

    Partial credit only applies when the crash is a genuine AssertionError.
    Any other exception (or a timeout, or no output at all) means the run
    never got far enough to verify anything past the crash, so it scores zero
    rather than being awarded partial credit inferred from stray "assert" text
    in the traceback.
    """
    w = task["weight"]
    if not syntax_ok:
        return {"score": 0, "max": w, "breakdown": "syntax error"}
    if run_result["passed"]:
        return {"score": w, "max": w, "breakdown": "all tests passed", "elapsed_s": round(elapsed, 2)}

    exc_type = _final_exception_type(run_result["stderr"])
    if exc_type != "AssertionError":
        label = exc_type if exc_type else "unknown failure (no diagnostic output)"
        return {"score": 0, "max": w, "breakdown": f"failed: {label}", "elapsed_s": round(elapsed, 2)}

    failed = run_result["stderr"].lower().count("assertionerror")
    total = task["test_cases"]
    passed_count = max(0, total - failed)
    score = round(w * (passed_count / total))
    breakdown = f"{passed_count}/{total} test groups passed (partial)"
    return {"score": score, "max": w, "breakdown": breakdown, "elapsed_s": round(elapsed, 2)}


# ──────────────────────────────────────────────────────────────────────────────
# COMPARE MODE
# ──────────────────────────────────────────────────────────────────────────────

def compare(file_a: str, file_b: str):
    """Print a side-by-side score breakdown for two result files."""
    with open(file_a) as f: a = json.load(f)
    with open(file_b) as f: b = json.load(f)

    print(f"\n{'='*60}")
    print(f"  BENCHMARK COMPARISON")
    print(f"  {a['label']}  vs  {b['label']}")
    print(f"{'='*60}")
    print(f"{'Task':<40} {''+a['label']:>10} {''+b['label']:>10}")
    print(f"{'-'*60}")

    total_a = total_b = max_total = 0
    for ta, tb in zip(a["tasks"], b["tasks"]):
        name = ta["name"][:38]
        sa, sb, mx = ta["score"]["score"], tb["score"]["score"], ta["score"]["max"]
        winner = " ◄" if sa > sb else (" ►" if sb > sa else "  ")
        print(f"{name:<40} {sa:>6}/{mx:<3} {sb:>6}/{mx:<3}{winner}")
        total_a += sa; total_b += sb; max_total += mx

    print(f"{'-'*60}")
    print(f"{'TOTAL':<40} {total_a:>6}/{max_total:<3} {total_b:>6}/{max_total:<3}")

    print(f"\n{'Time (s)':<40} {''+a['label']:>10} {''+b['label']:>10}")
    print(f"{'-'*60}")
    for ta, tb in zip(a["tasks"], b["tasks"]):
        name = ta["name"][:38]
        ea, eb = ta.get("elapsed_s", 0), tb.get("elapsed_s", 0)
        faster = " ◄" if ea < eb else (" ►" if eb < ea else "  ")
        print(f"{name:<40} {ea:>9.1f} {eb:>9.1f}{faster}")
    print(f"{'-'*60}")
    print(f"{'Avg':<40} {a['avg_elapsed_s']:>9.1f} {b['avg_elapsed_s']:>9.1f}")

    if total_a > total_b:
        print(f"\nWinner: {a['label']} (+{total_a - total_b} pts)")
    elif total_b > total_a:
        print(f"\nWinner: {b['label']} (+{total_b - total_a} pts)")
    else:
        print("\nResult: TIE")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    global API_BASE, MODEL

    parser = argparse.ArgumentParser(description="LLM Coding Benchmark — OpenAI-compatible API")
    parser.add_argument("--label",   required=False, help="Label for output file, e.g. --label gpt4o")
    parser.add_argument("--compare", nargs=2, metavar="FILE", help="Compare two result JSON files")
    parser.add_argument("--api",     default=API_BASE, help=f"API base URL (default: {API_BASE})")
    parser.add_argument("--model",   default=MODEL,    help="Model name sent in the API payload (default: default)")
    args = parser.parse_args()

    if args.compare:
        compare(args.compare[0], args.compare[1])
        return

    if not args.label:
        parser.error("--label required unless using --compare")

    API_BASE = args.api
    MODEL    = args.model

    print(f"\nBenchmark — {args.label}  [{datetime.now().strftime('%Y-%m-%d %H:%M')}]")
    print(f"API: {API_BASE}  |  Model: {MODEL}\n")

    results = {
        "label": args.label,
        "timestamp": datetime.now().isoformat(),
        "api": API_BASE,
        "model_requested": MODEL,
        "model_reported": "",
        "tasks": [],
    }
    total_score = max_score = 0
    elapsed_times = []

    out_file = f"results_{args.label}.json"

    def save():
        # Written after every task, not just at the end — a run can now take
        # a long time (unbounded max_tokens for reasoning models), so a run
        # interrupted partway through still leaves usable partial results.
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    for task in TASKS:
        print(f"  {task['name']} ... ", end="", flush=True)

        response, elapsed, model_reported = call_llm(task["prompt"])
        if model_reported and not results["model_reported"]:
            results["model_reported"] = model_reported

        if response.startswith("API_ERROR"):
            print(f"FAILED ({response})")
            results["tasks"].append({
                "id": task["id"], "name": task["name"],
                "score": {"score": 0, "max": task["weight"], "breakdown": response},
                "response": response, "code": "", "run": {}
            })
            max_score += task["weight"]
            save()
            continue

        code = extract_code(response)
        syntax_ok = is_valid_python(code)

        if not syntax_ok:
            run_result = {"passed": False, "stdout": "", "stderr": "syntax error", "returncode": 1}
        else:
            run_result = run_code(code, task["test_code"], task["pass_string"])

        score = score_task(task, run_result, syntax_ok, elapsed)
        elapsed_times.append(elapsed)

        status = "PASS" if run_result["passed"] else "FAIL"
        print(f"{status}  {score['score']}/{score['max']}pts  ({elapsed:.1f}s)")
        if not run_result["passed"] and run_result["stderr"]:
            print(f"    └─ {run_result['stderr'][:120]}")

        results["tasks"].append({
            "id": task["id"], "name": task["name"],
            "score": score, "elapsed_s": round(elapsed, 2),
            "syntax_ok": syntax_ok,
            "run": run_result,
            "code": code,
            "response": response,
        })
        total_score += score["score"]
        max_score   += score["max"]
        save()

    results["total_score"]   = total_score
    results["max_score"]     = max_score
    results["avg_elapsed_s"] = round(sum(elapsed_times) / len(elapsed_times), 2) if elapsed_times else 0
    save()

    print(f"\nTotal: {total_score}/{max_score}")
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
