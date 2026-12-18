/**
 * Blender Artisan backend adapter for Pi (Milestone 4, Stage B).
 *
 * Pi is the first supported EXTERNAL agent. This extension owns nothing but
 * the connection: conversation, reasoning, model selection, context and
 * session history stay with Pi; geometry, validation, authorization,
 * cancellation, checkpoints, persistence and diagnostics stay with the
 * Artisan backend. No model, key, prompt template, or inference code lives
 * in the backend; nothing here is hardcoded to a specific server.
 *
 * Configuration (environment):
 *   ARTISAN_BACKEND_URL   default http://127.0.0.1:8765
 *   ARTISAN_TOKEN         explicit token, or
 *   ARTISAN_TOKEN_PATH    backend token file (0600), default
 *                         <cwd>/.artisan/backend.token
 *
 * The seven modeling tools mirror the backend protocol; operation schemas are
 * fetched live from the registry (never duplicated in the adapter).
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import * as fs from "node:fs";
import * as path from "node:path";

const PROTOCOL = "artisan-agent-protocol";
const VERSION = 1;

type Ctx = { ui: { notify: (m: string, level?: string) => void; confirm?: (title: string, message: string) => Promise<boolean>; hasUI?: boolean } };

type BackendState = {
  url: string;
  token: string;
  connected: boolean;
  serverVersion?: string;
  registryRevision?: number;
  lastError?: string;
};

function readToken(): string {
  if (process.env.ARTISAN_TOKEN) return process.env.ARTISAN_TOKEN.trim();
  const tokenPath =
    process.env.ARTISAN_TOKEN_PATH ||
    path.join(process.cwd(), ".artisan", "backend.token");
  try {
    return fs.readFileSync(tokenPath, "utf8").trim();
  } catch {
    return "";
  }
}

let _rpcSeq = 0;

function makeClient(state: BackendState) {
  async function rpc(method: string, params: Record<string, unknown> = {}) {
    // module-level counter + randomness: request ids must stay unique across
    // client instances within the same millisecond (E_DUPLICATE otherwise)
    const id = `pi_${Date.now()}_${_rpcSeq++}_${Math.random().toString(36).slice(2, 8)}`;
    const res = await fetch(`${state.url}/rpc`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Artisan-Token": state.token,
      },
      body: JSON.stringify({
        protocol: PROTOCOL,
        version: VERSION,
        id,
        client: "pi-adapter",
        method,
        params,
      }),
      signal: AbortSignal.timeout(15000),
    });
    const payload = (await res.json()) as any;
    if (!res.ok || payload.ok === false) {
      const err = payload.error || { code: "E_INTERNAL", message: res.statusText };
      throw new Error(`${err.code}: ${err.message}`);
    }
    return payload.result || {};
  }

  async function invoke(
    tool: string,
    args: Record<string, unknown>,
    signal: AbortSignal | undefined,
    ctx: Ctx,
  ): Promise<Record<string, unknown>> {
    const handle = (await rpc("tools.invoke", { tool, arguments: args })) as any;
    if (!["queued", "awaiting_approval", "running"].includes(handle.state)) {
      return handle;
    }
    let asked = false;
    const deadline = Date.now() + 120000;
    for (;;) {
      if (signal?.aborted) {
        try { await rpc("cancel", { request_id: handle.request_id }); } catch { /* best effort */ }
        throw new Error("E_CANCELLED: cancelled by agent");
      }
      if (Date.now() > deadline) throw new Error("E_TIMEOUT: backend did not finish within 120s");
      const snap = (await rpc("request.get", { request_id: handle.request_id })) as any;
      if (snap.state === "awaiting_approval") {
        if (!asked) {
          asked = true;
          if (ctx?.ui?.confirm) {
            try {
              const ok = await ctx.ui.confirm(
                "Artisan approval",
                `Destructive operation '${snap.operation || tool}' requires approval.\nApprove in Pi? (Decline here leaves it pending for the Blender panel.)`,
              );
              await rpc("auth.decide", {
                approval_id: snap.approval_id,
                decision: ok ? "approve" : "reject",
                reason: ok ? "approved in Pi" : "declined in Pi",
              });
            } catch { /* user declined UI; panel fallback handles it */ }
          }
        }
      }
      if (["completed", "rejected", "cancelled", "failed"].includes(snap.state)) {
        return snap;
      }
      await new Promise((r) => setTimeout(r, 100));
    }
  }

  return { rpc, invoke };
}

function text(value: unknown) {
  return [{ type: "text" as const, text: JSON.stringify(value, null, 1) }];
}

export default function (pi: ExtensionAPI) {
  const state: BackendState = {
    url: process.env.ARTISAN_BACKEND_URL || "http://127.0.0.1:8765",
    token: "",
    connected: false,
  };

  pi.on("session_start", async (_event, ctx) => {
    state.token = readToken();
    const client = makeClient(state);
    try {
      const hello = (await client.rpc("hello", { client: "pi-adapter" })) as any;
      state.connected = true;
      state.serverVersion = hello.server_version;
      state.registryRevision = hello.registry_revision;
      ctx.ui.notify(
        `Artisan backend connected (protocol v${hello.version}, server ${hello.server_version})`,
        "info",
      );
    } catch (err: any) {
      state.connected = false;
      state.lastError = String(err?.message || err);
      ctx.ui.notify(`Artisan backend unreachable: ${state.lastError}`, "error");
    }
  });

  pi.registerCommand("artisan-status", {
    description: "Show Artisan backend connection status",
    handler: async (_args, ctx) => {
      ctx.ui.notify(
        state.connected
          ? `connected ${state.url} (server ${state.serverVersion}, rev ${state.registryRevision})`
          : `disconnected: ${state.lastError || "connection not tried"}`,
        state.connected ? "info" : "warning",
      );
    },
  });

  const TOOLS: Array<{
    name: string;
    description: string;
    parameters: any;
    needsSignal?: boolean;
    map: (args: any) => { tool: string; args: Record<string, unknown> };
  }> = [
    {
      name: "artisan_discover",
      description: "Search the Blender Artisan modeling API (namespace/query filters).",
      parameters: Type.Object({
        namespace: Type.Optional(Type.String()),
        query: Type.Optional(Type.String()),
      }),
      map: (a) => ({ tool: "discover", args: a }),
    },
    {
      name: "artisan_describe",
      description: "Authoritative typed schema + registry revision for one operation.",
      parameters: Type.Object({ operation: Type.String() }),
      map: (a) => ({ tool: "describe", args: a }),
    },
    {
      name: "artisan_execute",
      description:
        "Execute a validated modeling operation. Destructive operations are gated by backend authorization.",
      parameters: Type.Object({
        operation: Type.String(),
        parameters: Type.Optional(Type.Record(Type.String(), Type.Any())),
      }),
      map: (a) => ({
        tool: "execute",
        args: { operation: a.operation, parameters: a.parameters || {} },
      }),
    },
    {
      name: "artisan_inspect",
      description: "Inspect the scene or one object: measured geometry facts.",
      parameters: Type.Object({ target: Type.Optional(Type.String()) }),
      map: (a) => ({ tool: "inspect", args: a }),
    },
    {
      name: "artisan_evaluate",
      description:
        "Evaluate a target: kind=metrics (measured facts) or kind=renders (render paths; vision judging is the agent's decision).",
      parameters: Type.Object({
        target: Type.String(),
        kind: Type.Union([Type.Literal("metrics"), Type.Literal("renders")]),
        views: Type.Optional(Type.Array(Type.String())),
      }),
      map: (a) => ({ tool: "evaluate", args: a }),
    },
    {
      name: "artisan_checkpoint",
      description:
        "checkpoint save/list/restore/restore_status (restore is destructive, gated, and records a durable transaction).",
      parameters: Type.Object({
        action: Type.Union([
          Type.Literal("save"),
          Type.Literal("list"),
          Type.Literal("restore"),
          Type.Literal("restore_status"),
        ]),
        label: Type.Optional(Type.String()),
        checkpoint_id: Type.Optional(Type.String()),
        transaction_id: Type.Optional(Type.String()),
      }),
      map: (a) => ({ tool: "checkpoint", args: a }),
    },
    {
      name: "artisan_finish",
      description:
        "Record backend operation completion in the project. Conversational completion is owned by Pi, not the backend.",
      parameters: Type.Object({
        success: Type.Boolean(),
        summary: Type.String(),
      }),
      map: (a) => ({ tool: "finish", args: a }),
    },
  ];

  for (const t of TOOLS) {
    pi.registerTool({
      name: t.name,
      label: t.name,
      description: t.description,
      parameters: t.parameters,
      async execute(_toolCallId, params, signal, _onUpdate, ctx) {
        if (!state.token) state.token = readToken();
        const client = makeClient(state);
        try {
          const { tool, args } = t.map(params);
          const snap = await client.invoke(tool, args, signal, ctx as any);
          state.connected = true;
          return {
            content: text(snap),
            details: snap,
            isError: snap?.state === "failed" || snap?.state === "rejected",
          };
        } catch (err: any) {
          state.connected = false;
          state.lastError = String(err?.message || err);
          return {
            content: text({
              ok: false,
              error: { code: "E_CONNECTION", message: state.lastError },
            }),
            details: { ok: false },
            isError: true,
          };
        }
      },
    });
  }
}