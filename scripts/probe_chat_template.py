#!/usr/bin/env python3
"""
Probe the chat template for router-shaped conversation shapes.

Qwen3.8's official template asserts on conversation SHAPE (system message must be
first; a user query must exist outside tool_response). llama.cpp's autoparser probes
any template with synthetic sequences that trip those, so a tools request returns
HTTP 400 before a token is generated. Agents that inject a system message
mid-conversation hit it in normal use.

Run after changing the template or updating llama.cpp.
"""
import json, urllib.request
def call(msgs, tools=None, label=""):
    b={"model":"qwen3.8-27b-rvn","messages":msgs,"max_tokens":24,"temperature":1.0}
    if tools: b["tools"]=tools
    r=urllib.request.Request("http://localhost:11434/v1/chat/completions",
        data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(r,timeout=900) as x:
            d=json.load(x); print(f"  {label:38} OK   {str(d['choices'][0]['message'].get('content'))[:36]!r}")
            return True
    except Exception as e:
        body = e.read().decode()[:150] if hasattr(e,'read') else str(e)[:150]
        print(f"  {label:38} FAIL {body}")
        return False

T=[{"type":"function","function":{"name":"add","description":"add two numbers",
   "parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}}]

# CONTROL: the shape the template expects
call([{"role":"system","content":"You are helpful."},{"role":"user","content":"say hi"}],
     label="control: system first")
# The router-shaped cases the research flags
call([{"role":"user","content":"hi"},{"role":"system","content":"Be terse."},
      {"role":"user","content":"say hi"}], label="system MID-conversation")
call([{"role":"user","content":"say hi"}], label="no system message at all")
call([{"role":"system","content":"You are helpful."},{"role":"user","content":"add 2 and 3"}],
     tools=T, label="tools + system first")
call([{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},
      {"role":"system","content":"Be terse."},{"role":"user","content":"add 2 and 3"}],
     tools=T, label="tools + system mid-conversation")
