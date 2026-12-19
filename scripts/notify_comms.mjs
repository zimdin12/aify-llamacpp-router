// Post one aify-comms message from a script, as llama-manager.
// Uses the host's installed comms client, so the endpoint and credential come from the same
// place the MCP tools use; this script never reads or prints the key.
// Usage: node notify_comms.mjs <to> <subject> <body>
// Exit 0 when the service accepted the message, 1 otherwise (the reason goes to stderr).
import { pathToFileURL } from "node:url";
import { join } from "node:path";
import { homedir } from "node:os";
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";

const [to, subject, body] = process.argv.slice(2);
if (!to || !subject || !body) {
  console.error("usage: node notify_comms.mjs <to> <subject> <body>");
  process.exit(1);
}

const bridge = join(homedir(), ".aify-comms", "mcp", "stdio");
const { AIFY_SERVER_URL, makeAifyHttpCall } = await import(pathToFileURL(join(bridge, "aify-http.mjs")).href);
// The key lives in aify-env's credential store, named by the service registry
// (~/.aify/services.json, entry aify-comms); comms-tech-lead's supported path for host scripts.
// The module is the bridge's internal file, so a reinstall can move it: the failure then shows
// as a non-zero exit in the watchdog log.
const { keyForEndpoint } = await import(pathToFileURL(join(bridge, "registry-credential.mjs")).href);
// The client reads CLAUDE_MCP_SERVER_URL / AIFY_SERVER_URL, which only the MCP server's own env
// block sets; an agent shell carries AIFY_COMMS_URL instead. 8800 is the host's comms service.
const url = AIFY_SERVER_URL || process.env.AIFY_COMMS_URL || "http://127.0.0.1:8800";
const { key } = keyForEndpoint({
  env: process.env, readFile: (p) => readFileSync(p, "utf8"), join, homeDir: homedir(), endpoint: url,
  onRefusal: (reason) => console.error(`no comms credential: ${reason}`),
});
if (!key) process.exit(1);
const httpCall = makeAifyHttpCall(url, key);

try {
  const r = await httpCall("POST", "/messages/send", {
    from_agent: process.env.AIFY_AGENT_ID || "llama-manager",
    to, type: "info", subject, body, priority: "high", clientNonce: randomUUID(),
  });
  if (!r || r.ok === false) {
    console.error(`comms refused: ${JSON.stringify(r)}`);
    process.exit(1);
  }
  console.log(`sent ${r.messageId} to ${(r.recipients || []).join(",")}`);
} catch (e) {
  console.error(`comms send failed: ${e.message}`);
  process.exit(1);
}
