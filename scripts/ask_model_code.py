#!/usr/bin/env python3
"""Ask the local model to solve one task from TASKS.md; save the extracted code."""
import argparse, json, re, sys, time, urllib.request

def chat(model, prompt, max_tokens=24000):
    p = {"model": model,
         "messages": [{"role": "system", "content":
                       "You are an expert Python engineer. Output a single complete "
                       "Python file. Standard library only. No tests, no example usage, "
                       "no __main__ block. Match the requested names and signatures exactly."},
                      {"role": "user", "content": prompt}],
         "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95}
    r = urllib.request.Request("http://localhost:11434/v1/chat/completions",
                               data=json.dumps(p).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=3600) as x:
        d = json.load(x)
    return time.perf_counter() - t0, d

def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    return text

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3.8-27b-rvn")
ap.add_argument("--task", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

spec = open("docs/benchmarks/codequality/TASKS.md", encoding="utf-8").read()
sections = re.split(r"^## ", spec, flags=re.M)
task = [s for s in sections if s.startswith(f"Task {a.task}")][0]

prompt = ("Implement the following task as a single complete Python file.\n\n## " + task)
dt, d = chat(a.model, prompt)
msg = d["choices"][0]["message"]
content = msg.get("content") or ""
reasoning = msg.get("reasoning_content") or ""
code = extract_code(content)
open(a.out, "w", encoding="utf-8").write(code)
u = d["usage"]
print(f"  task{a.task}: {dt:6.1f}s  {u['completion_tokens']:>5} tok  "
      f"finish={d['choices'][0]['finish_reason']}  -> {a.out} ({len(code)} chars)")
if reasoning:
    print(f"           (reasoning_content: {len(reasoning)} chars)")
