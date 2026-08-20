#!/usr/bin/env python3
"""Prefill + decode on a REALISTIC prompt. A short prompt makes prefill tok/s
meaningless because fixed overhead dominates."""
import json, random, sys, urllib.request
port = sys.argv[1] if len(sys.argv) > 1 else "8080"
nw = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
B = f"http://localhost:{port}"
rnd = random.Random(4)
V = ("the service shall validate each request against the declared schema and emit a "
     "structured audit record containing actor resource outcome and latency").split()
doc = " ".join(rnd.choice(V) for _ in range(nw))

def post(p):
    r = urllib.request.Request(B + "/completion", data=json.dumps(p).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3600) as x:
        return json.load(x)

post({"prompt": "warm", "n_predict": 4})                      # discard first
d = post({"prompt": doc + "\nSummarize in one sentence.", "n_predict": 80,
          "temperature": 0, "cache_prompt": False})
t = d.get("timings", {})
print(f"    prefill {t.get('prompt_per_second',0):8.0f} tok/s over {t.get('prompt_n',0):>7} tok"
      f"   decode {t.get('predicted_per_second',0):7.1f} tok/s")
