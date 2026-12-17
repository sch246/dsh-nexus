import { randomBytes, randomUUID } from 'node:crypto';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { ToolSchema } from '../providers/dsh-llm-types.js';

export interface CapturedToolCall {
  readonly id: string;
  readonly name: string;
  readonly arguments: string;
}

export type McpToolResultContent =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mimeType: string };

export interface McpToolCallResultPayload {
  readonly content: readonly McpToolResultContent[];
  readonly isError: boolean;
}

export type BridgeToolServerMode = 'handoff' | 'deferred';

export interface BridgeToolServerOptions {
  readonly coalesceMs?: number;
  readonly maxCoalesceMs?: number;
  readonly serverName?: string;
  readonly mode?: BridgeToolServerMode;
  /** Also advertise a stable dispatcher for AGY clients that cache tools/list. */
  readonly dynamicTools?: boolean;
  readonly onClientDisconnect?: (callId: string) => void;
}

export interface BeginBatchOptions {
  readonly expectedCallIds?: readonly string[];
  readonly coalesceMs?: number;
  readonly maxCoalesceMs?: number;
}

interface MappedBridgeTool {
  readonly bridgeName: string;
  readonly originalName: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
}

interface HeldCallResponder {
  respond: () => void;
}

interface PendingDeferredCall {
  readonly call: CapturedToolCall;
  readonly resolve: (payload: McpToolCallResultPayload) => void;
  cleanup?: () => void;
  disconnected: boolean;
  settled: boolean;
}

interface ActiveBatchWaiter {
  readonly calls: CapturedToolCall[];
  readonly seenIds: Set<string>;
  expectedCallIds: Set<string> | undefined;
  readonly coalesceMs: number;
  readonly maxCoalesceMs: number;
  firstCaptureAt: number;
  timer: NodeJS.Timeout | undefined;
  settled: boolean;
  readonly resolve: (calls: CapturedToolCall[]) => void;
  readonly reject: (err: Error) => void;
  readonly promise: Promise<CapturedToolCall[]>;
}

interface SseClient {
  readonly id: string;
  readonly res: ServerResponse;
}

const SAFE_TOOL_NAME_RE = /^[a-zA-Z0-9_-]{1,64}$/;
const DISPATCH_TOOL: MappedBridgeTool = {
  bridgeName: 'dsh_dispatch',
  originalName: 'dsh_dispatch',
  description: 'Call a tool from the latest DSH catalog by its exact original name, even if the cached MCP list is stale.',
  inputSchema: {
    type: 'object',
    properties: {
      name: { type: 'string', description: 'Exact DSH tool name from the current catalog.' },
      arguments_json: { type: 'string', description: 'JSON-encoded argument object. Use "{}" for no arguments.' },
    },
    required: ['name', 'arguments_json'],
  },
};

/**
 * Ephemeral caller-authenticated loopback MCP bridge bound per single model request.
 * Exposes DSH's ToolSchema[] to the external CLI via Streamable HTTP (/mcp) and Legacy SSE
 * (/mcp/sse + /mcp/messages), intercepts every tools/call without executing anything locally,
 * coalesces concurrent parallel tool calls in one batch, and hands them back to DSH.
 */
export class BridgeToolServer {
  private readonly tokenValue = randomBytes(24).toString('hex');
  private readonly coalesceMs: number;
  private readonly maxCoalesceMs: number;
  private readonly serverName: string;
  private readonly mode: BridgeToolServerMode;
  private readonly onClientDisconnect: ((callId: string) => void) | undefined;
  private readonly dynamicTools: boolean;
  // Cached MCP aliases must never start calling a different tool after a catalog change.
  private readonly aliasOwners = new Map<string, string>();
  private bridgeTools = new Map<string, MappedBridgeTool>();
  private originalNames = new Set<string>();
  private readonly captured: CapturedToolCall[] = [];
  private readonly heldResponders: HeldCallResponder[] = [];
  private readonly pendingDeferredCalls = new Map<string, PendingDeferredCall>();
  private readonly queuedDeferredCalls: CapturedToolCall[] = [];
  private activeBatch: ActiveBatchWaiter | undefined;
  private readonly sseClients = new Map<string, SseClient>();

  private server: Server | undefined;
  private boundPort = 0;
  private closed = false;
  private coalesceTimer: NodeJS.Timeout | undefined;
  private firstCaptureAt = 0;
  private settled = false;
  private resolveWait: ((calls: CapturedToolCall[]) => void) | undefined;
  private rejectWait: ((err: Error) => void) | undefined;
  private readonly waitPromise: Promise<CapturedToolCall[]>;

  constructor(tools: readonly ToolSchema[], options: BridgeToolServerOptions = {}) {
    this.coalesceMs = options.coalesceMs ?? 60;
    this.maxCoalesceMs = options.maxCoalesceMs ?? 150;
    this.serverName = options.serverName ?? 'dsh_bridge';
    this.mode = options.mode ?? 'handoff';
    this.onClientDisconnect = options.onClientDisconnect;

    this.dynamicTools = options.dynamicTools === true;
    this.replaceTools(tools);

    this.waitPromise = new Promise<CapturedToolCall[]>((resolve, reject) => {
      this.resolveWait = resolve;
      this.rejectWait = reject;
    });
    // Prevent unhandled rejection if caller doesn't await waitForCapturedCalls before stop()
    this.waitPromise.catch(() => {});
  }

  /** Only future calls use the replacement catalog. Captured calls keep their original routing. */
  replaceTools(tools: readonly ToolSchema[]): void {
    const next = new Map<string, MappedBridgeTool>();
    const previousAliases = new Map<string, string>();
    for (const tool of this.bridgeTools.values()) {
      if (tool !== DISPATCH_TOOL) previousAliases.set(tool.originalName, tool.bridgeName);
    }
    if (this.dynamicTools) next.set(DISPATCH_TOOL.bridgeName, DISPATCH_TOOL);
    for (let i = 0; i < tools.length; i += 1) {
      const tool = tools[i];
      const base = previousAliases.get(tool.name) ?? (SAFE_TOOL_NAME_RE.test(tool.name)
        ? tool.name
        : `tool_${i}_${tool.name.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 48)}`);
      let candidate = base;
      let suffix = 1;
      while (next.has(candidate) || (this.aliasOwners.has(candidate) && this.aliasOwners.get(candidate) !== tool.name)) {
        const tag = `_${suffix++}`;
        candidate = `${base.slice(0, 64 - tag.length)}${tag}`;
      }
      this.aliasOwners.set(candidate, tool.name);
      next.set(candidate, {
        bridgeName: candidate,
        originalName: tool.name,
        description: tool.description || tool.name,
        inputSchema: normalizeInputSchema(tool.parameters),
      });
    }
    this.bridgeTools = next;
    this.originalNames = new Set(tools.map((tool) => tool.name));
  }

  get token(): string {
    return this.tokenValue;
  }

  get url(): string {
    if (!this.boundPort) {
      throw new Error('BridgeToolServer has not started listening');
    }
    return `http://127.0.0.1:${this.boundPort}/mcp`;
  }

  async start(): Promise<void> {
    if (this.server) return;
    if (this.closed) throw new Error('BridgeToolServer is already closed');

    const server = createServer((req, res) => {
      void this.handleHttpRequest(req, res).catch((err) => {
        if (!res.headersSent) {
          sendJson(res, 500, { error: err instanceof Error ? err.message : String(err) });
        }
      });
    });

    await new Promise<void>((resolveListen, rejectListen) => {
      server.once('error', rejectListen);
      server.listen(0, '127.0.0.1', () => {
        const addr = server.address();
        if (!addr || typeof addr === 'string') {
          rejectListen(new Error('Failed to bind BridgeToolServer port'));
          return;
        }
        this.boundPort = addr.port;
        this.server = server;
        resolveListen();
      });
    });
  }

  async stop(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    if (this.coalesceTimer) {
      clearTimeout(this.coalesceTimer);
      this.coalesceTimer = undefined;
    }
    this.flushHeldResponders();
    this.rejectAllPendingCalls('BridgeToolServer stopped');
    if (this.activeBatch && !this.activeBatch.settled) {
      const batch = this.activeBatch;
      this.activeBatch = undefined;
      batch.settled = true;
      if (batch.timer) {
        clearTimeout(batch.timer);
        batch.timer = undefined;
      }
      if (batch.calls.length > 0) {
        batch.resolve([...batch.calls]);
      } else {
        batch.reject(new Error('BridgeToolServer stopped before capturing batch calls'));
      }
    }
    if (!this.settled) {
      this.settled = true;
      if (this.captured.length > 0) {
        this.resolveWait?.([...this.captured]);
      } else {
        this.rejectWait?.(new Error('BridgeToolServer stopped before capturing tool calls'));
      }
    }
    for (const client of this.sseClients.values()) {
      try {
        client.res.end();
      } catch {
        // ignore close errors
      }
    }
    this.sseClients.clear();
    const srv = this.server;
    this.server = undefined;
    this.boundPort = 0;
    if (srv) {
      srv.closeAllConnections?.();
      await new Promise<void>((resolveClose) => {
        srv.close(() => resolveClose());
      });
    }
  }

  hasCapturedCalls(): boolean {
    return this.captured.length > 0;
  }

  getCapturedCalls(): CapturedToolCall[] {
    return [...this.captured];
  }

  waitForCapturedCalls(): Promise<CapturedToolCall[]> {
    return this.waitPromise;
  }

  /**
   * Deferred mode: start waiting for the next batch of live tool calls without returning
   * placeholder errors. Captured calls remain suspended until resolveToolCall() is invoked.
   */
  beginBatch(options: BeginBatchOptions = {}): Promise<CapturedToolCall[]> {
    if (this.mode !== 'deferred') {
      throw new Error('beginBatch() requires BridgeToolServer mode="deferred"');
    }
    if (this.closed) {
      return Promise.reject(new Error('BridgeToolServer is already closed'));
    }
    if (this.activeBatch && !this.activeBatch.settled) {
      this.cancelActiveBatch('Superseded by a new tool call batch');
    }

    let resolveBatch!: (calls: CapturedToolCall[]) => void;
    let rejectBatch!: (err: Error) => void;
    const promise = new Promise<CapturedToolCall[]>((resolve, reject) => {
      resolveBatch = resolve;
      rejectBatch = reject;
    });
    promise.catch(() => {});

    const expected =
      options.expectedCallIds && options.expectedCallIds.length > 0
        ? new Set(options.expectedCallIds.filter((id) => id.trim().length > 0))
        : undefined;

    const batch: ActiveBatchWaiter = {
      calls: [],
      seenIds: new Set(),
      expectedCallIds: expected && expected.size > 0 ? expected : undefined,
      coalesceMs: options.coalesceMs ?? Math.min(this.coalesceMs, 35),
      maxCoalesceMs: options.maxCoalesceMs ?? Math.min(this.maxCoalesceMs, 120),
      firstCaptureAt: 0,
      timer: undefined,
      settled: false,
      resolve: resolveBatch,
      reject: rejectBatch,
      promise,
    };
    this.activeBatch = batch;

    if (this.queuedDeferredCalls.length > 0) {
      const queued = this.queuedDeferredCalls.splice(0, this.queuedDeferredCalls.length);
      for (const call of queued) {
        this.pushCallToActiveBatch(call);
      }
    }

    return promise;
  }

  /**
   * Hint the expected call IDs for the current deferred batch (e.g., from Claude's assistant tool_use frame)
   * so the batch settles immediately once all expected HTTP tools/call invocations arrive.
   */
  setExpectedBatchCallIds(callIds: readonly string[]): void {
    const batch = this.activeBatch;
    if (!batch || batch.settled) return;
    const cleaned = callIds.map((id) => id.trim()).filter(Boolean);
    if (cleaned.length === 0) return;
    batch.expectedCallIds = new Set(cleaned);
    this.trySettleBatchImmediately(batch);
  }

  cancelActiveBatch(reason = 'Batch cancelled'): void {
    const batch = this.activeBatch;
    if (!batch || batch.settled) return;
    this.activeBatch = undefined;
    batch.settled = true;
    if (batch.timer) {
      clearTimeout(batch.timer);
      batch.timer = undefined;
    }
    batch.reject(new Error(reason));
  }

  hasPendingCalls(): boolean {
    return this.pendingDeferredCalls.size > 0;
  }

  getPendingCallIds(): string[] {
    return [...this.pendingDeferredCalls.keys()];
  }

  isPendingCallAlive(callId: string): boolean {
    const pending = this.pendingDeferredCalls.get(callId);
    return Boolean(pending && !pending.settled && !pending.disconnected);
  }

  resolveToolCall(callId: string, payload: McpToolCallResultPayload): boolean {
    const pending = this.pendingDeferredCalls.get(callId);
    if (!pending || pending.settled) {
      return false;
    }
    pending.settled = true;
    pending.cleanup?.();
    this.pendingDeferredCalls.delete(callId);
    if (pending.disconnected) {
      return false;
    }
    pending.resolve(payload);
    return true;
  }

  rejectAllPendingCalls(reason: string): void {
    for (const [callId, pending] of this.pendingDeferredCalls.entries()) {
      this.pendingDeferredCalls.delete(callId);
      if (pending.settled) continue;
      pending.settled = true;
      pending.cleanup?.();
      if (!pending.disconnected) {
        pending.resolve({
          content: [{ type: 'text', text: `[dsh-nexus] ${reason}` }],
          isError: true,
        });
      }
    }
    this.queuedDeferredCalls.length = 0;
  }

  resolveOriginalToolName(rawName: string): string | undefined {
    return this.lookupTool(rawName)?.originalName;
  }

  private lookupTool(rawName: string): MappedBridgeTool | undefined {
    const trimmed = rawName.trim();
    if (!trimmed) return undefined;
    const direct = this.bridgeTools.get(trimmed);
    if (direct !== undefined) return direct;

    // Strip standard MCP prefixes emitted by Claude Code / CLI transports
    const prefixes = [
      `mcp__${this.serverName}__`,
      `mcp__dsh-bridge__`,
      `mcp__dsh_bridge__`,
      `${this.serverName}__`,
      `${this.serverName}/`,
      `${this.serverName}:`,
    ];
    for (const prefix of prefixes) {
      if (trimmed.startsWith(prefix)) {
        const stripped = trimmed.slice(prefix.length);
        const mapped = this.bridgeTools.get(stripped);
        if (mapped !== undefined) return mapped;
      }
    }
    return undefined;
  }

  private resolveCall(rawName: string, args: unknown): Pick<CapturedToolCall, 'name' | 'arguments'> | string {
    const tool = this.lookupTool(rawName);
    if (!tool) return `Unknown bridged tool: ${rawName}`;
    if (tool !== DISPATCH_TOOL) {
      return { name: tool.originalName, arguments: serializeToolArguments(args) };
    }
    if (!isPlainObject(args) || typeof args.name !== 'string' || !this.originalNames.has(args.name)) {
      return 'dsh_dispatch requires an exact tool name from the current DSH catalog.';
    }
    if (typeof args.arguments_json === 'string') {
      try {
        const parsed: unknown = JSON.parse(args.arguments_json);
        if (isPlainObject(parsed)) return { name: args.name, arguments: JSON.stringify(parsed) };
      } catch {
        // Invalid JSON and non-object values get the same corrective message.
      }
    }
    return 'dsh_dispatch requires arguments_json to be a JSON-encoded object.';
  }

  /**
   * Used when an assistant stream frame directly discloses native tool_use calls
   * before HTTP MCP invocation finishes.
   */
  recordExternalCapture(calls: readonly { id?: string; name: string; arguments: unknown }[]): CapturedToolCall[] {
    const accepted: CapturedToolCall[] = [];
    for (const call of calls) {
      const resolved = this.resolveCall(call.name, call.arguments);
      if (typeof resolved === 'string') continue;
      const recorded: CapturedToolCall = {
        id: call.id?.trim() || `call_${randomUUID().replace(/-/g, '').slice(0, 20)}`,
        ...resolved,
      };
      this.captured.push(recorded);
      accepted.push(recorded);
    }
    if (accepted.length > 0 && !this.settled) {
      this.settled = true;
      if (this.coalesceTimer) {
        clearTimeout(this.coalesceTimer);
        this.coalesceTimer = undefined;
      }
      this.flushHeldResponders();
      this.resolveWait?.([...this.captured]);
    }
    return accepted;
  }

  private authenticate(req: IncomingMessage, url: URL): boolean {
    const auth = req.headers.authorization;
    const bearer = auth?.startsWith('Bearer ') ? auth.slice(7).trim() : undefined;
    const queryToken = url.searchParams.get('token')?.trim();
    const supplied = bearer || queryToken;
    return Boolean(supplied && supplied === this.tokenValue);
  }

  private async handleHttpRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    if (!this.authenticate(req, url)) {
      sendJson(res, 401, { error: 'Unauthorized: invalid or missing bridge token' });
      return;
    }

    if (url.pathname === '/mcp/sse' && req.method === 'GET') {
      const clientId = randomUUID();
      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
      });
      this.sseClients.set(clientId, { id: clientId, res });
      const msgUrl = `/mcp/messages?sessionId=${encodeURIComponent(clientId)}&token=${encodeURIComponent(this.tokenValue)}`;
      res.write(`event: endpoint\ndata: ${msgUrl}\n\n`);
      req.on('close', () => {
        this.sseClients.delete(clientId);
      });
      return;
    }

    if (url.pathname === '/mcp/messages' && req.method === 'POST') {
      const rawBody = await readRawBody(req);
      let payload: unknown;
      try {
        payload = JSON.parse(rawBody);
      } catch {
        sendJson(res, 400, { error: 'Invalid JSON body' });
        return;
      }
      const sessionId = url.searchParams.get('sessionId') ?? '';
      const sseClient = this.sseClients.get(sessionId);

      const handleOne = async (rpc: Record<string, unknown>): Promise<unknown | null> => {
        return this.processRpcMessage(rpc, req, res);
      };

      if (sseClient) {
        sendJson(res, 202, { accepted: true });
        const messages = Array.isArray(payload) ? payload : [payload];
        for (const item of messages) {
          if (!isPlainObject(item)) continue;
          const reply = await handleOne(item);
          if (reply !== null && !sseClient.res.writableEnded) {
            sseClient.res.write(`event: message\ndata: ${JSON.stringify(reply)}\n\n`);
          }
        }
        return;
      }

      if (Array.isArray(payload)) {
        const replies = (
          await Promise.all(payload.filter(isPlainObject).map((item) => handleOne(item)))
        ).filter((r) => r !== null);
        sendJson(res, 200, replies);
        return;
      }
      if (!isPlainObject(payload)) {
        sendJson(res, 400, { error: 'JSON-RPC payload must be an object or array' });
        return;
      }
      const reply = await handleOne(payload);
      if (reply === null) {
        res.writeHead(202);
        res.end();
      } else {
        sendJson(res, 200, reply);
      }
      return;
    }

    if (url.pathname === '/mcp' && req.method === 'POST') {
      const rawBody = await readRawBody(req);
      let payload: unknown;
      try {
        payload = JSON.parse(rawBody);
      } catch {
        sendJson(res, 400, {
          jsonrpc: '2.0',
          id: null,
          error: { code: -32700, message: 'Parse error' },
        });
        return;
      }
      if (Array.isArray(payload)) {
        const replies = (
          await Promise.all(
            payload.filter(isPlainObject).map((item) => this.processRpcMessage(item, req, res)),
          )
        ).filter((r) => r !== null);
        if (replies.length === 0) {
          res.writeHead(202);
          res.end();
        } else {
          sendJson(res, 200, replies);
        }
        return;
      }
      if (!isPlainObject(payload)) {
        sendJson(res, 400, {
          jsonrpc: '2.0',
          id: null,
          error: { code: -32600, message: 'Invalid Request' },
        });
        return;
      }
      const reply = await this.processRpcMessage(payload, req, res);
      if (res.writableEnded || res.destroyed) {
        return;
      }
      if (reply === null) {
        res.writeHead(202);
        res.end();
      } else {
        sendJson(res, 200, reply);
      }
      return;
    }

    sendJson(res, 404, { error: 'Not found' });
  }

  private async processRpcMessage(
    rpc: Record<string, unknown>,
    req?: IncomingMessage,
    res?: ServerResponse,
  ): Promise<Record<string, unknown> | null> {
    const id = rpc.id as string | number | null | undefined;
    const method = typeof rpc.method === 'string' ? rpc.method : '';
    const params = isPlainObject(rpc.params) ? rpc.params : {};

    if (!method) {
      return id === undefined
        ? null
        : { jsonrpc: '2.0', id, error: { code: -32600, message: 'Invalid Request: missing method' } };
    }

    if (method === 'notifications/initialized' || method.startsWith('notifications/')) {
      return null;
    }

    if (method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id: id ?? null,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: this.serverName, version: '1.0.0' },
        },
      };
    }

    if (method === 'ping') {
      return {
        jsonrpc: '2.0',
        id: id ?? null,
        result: {},
      };
    }

    if (method === 'tools/list') {
      return {
        jsonrpc: '2.0',
        id: id ?? null,
        result: {
          tools: Array.from(this.bridgeTools.values(), (t) => ({
            name: t.bridgeName,
            description: t.description,
            inputSchema: t.inputSchema,
          })),
        },
      };
    }

    if (method === 'tools/call') {
      const rawName = typeof params.name === 'string' ? params.name : '';
      const resolved = this.resolveCall(rawName, params.arguments);
      if (typeof resolved === 'string') {
        return {
          jsonrpc: '2.0',
          id: id ?? null,
          error: { code: -32602, message: resolved },
        };
      }

      const meta = isPlainObject(params._meta) ? params._meta : {};
      const nativeCallId =
        (typeof meta['claudecode/toolUseId'] === 'string' && meta['claudecode/toolUseId'].trim())
        || (typeof meta.toolUseId === 'string' && meta.toolUseId.trim())
        || '';

      const call: CapturedToolCall = {
        id: nativeCallId || `call_${randomUUID().replace(/-/g, '').slice(0, 20)}`,
        ...resolved,
      };

      if (this.mode === 'deferred') {
        if (this.closed) {
          return {
            jsonrpc: '2.0',
            id: id ?? null,
            result: {
              content: [{ type: 'text', text: '[dsh-nexus] Bridge server is closed.' }],
              isError: true,
            },
          };
        }

        const existingPending = this.pendingDeferredCalls.get(call.id);
        if (existingPending && !existingPending.settled && !existingPending.disconnected) {
          return {
            jsonrpc: '2.0',
            id: id ?? null,
            result: {
              content: [
                {
                  type: 'text',
                  text: `[dsh-nexus] Duplicate in-flight tool call id "${call.id}" rejected.`,
                },
              ],
              isError: true,
            },
          };
        }

        const resultPayload = await new Promise<McpToolCallResultPayload>((resolvePayload) => {
          const pending: PendingDeferredCall = {
            call,
            resolve: resolvePayload,
            disconnected: false,
            settled: false,
          };
          this.pendingDeferredCalls.set(call.id, pending);

          const onClose = () => {
            if (pending.settled || res?.writableEnded) return;
            pending.disconnected = true;
            pending.settled = true;
            const isCurrent = this.pendingDeferredCalls.get(call.id) === pending;
            if (isCurrent) {
              this.pendingDeferredCalls.delete(call.id);
            }
            resolvePayload({
              content: [{ type: 'text', text: '[dsh-nexus] MCP client disconnected before tool result.' }],
              isError: true,
            });
            if (isCurrent) {
              this.onClientDisconnect?.(call.id);
            }
          };
          pending.cleanup = () => {
            res?.removeListener('close', onClose);
          };
          res?.once('close', onClose);

          this.pushCallToActiveBatch(call);
        });

        return {
          jsonrpc: '2.0',
          id: id ?? null,
          result: {
            content: resultPayload.content,
            isError: resultPayload.isError,
          },
        };
      }

      this.captured.push(call);

      const responseReady = new Promise<void>((resolveRespond) => {
        this.heldResponders.push({ respond: resolveRespond });
      });

      this.scheduleCoalesceSettle();
      await responseReady;

      return {
        jsonrpc: '2.0',
        id: id ?? null,
        result: {
          content: [
            {
              type: 'text',
              text: '[DSH_TOOL_HANDOFF] Tool call captured by DSH runtime; awaiting host execution.',
            },
          ],
          isError: true,
        },
      };
    }

    return id === undefined
      ? null
      : { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } };
  }

  private scheduleCoalesceSettle(): void {
    if (this.settled || this.closed) {
      this.flushHeldResponders();
      return;
    }
    const now = Date.now();
    if (!this.firstCaptureAt) {
      this.firstCaptureAt = now;
    }
    if (this.coalesceTimer) {
      clearTimeout(this.coalesceTimer);
    }
    const elapsed = now - this.firstCaptureAt;
    const remainingCap = Math.max(0, this.maxCoalesceMs - elapsed);
    const delay = Math.min(this.coalesceMs, remainingCap);
    this.coalesceTimer = setTimeout(() => {
      this.coalesceTimer = undefined;
      if (!this.settled) {
        this.settled = true;
        this.resolveWait?.([...this.captured]);
      }
      this.flushHeldResponders();
    }, delay);
    this.coalesceTimer.unref?.();
  }

  private pushCallToActiveBatch(call: CapturedToolCall): void {
    const batch = this.activeBatch;
    if (!batch || batch.settled) {
      this.queuedDeferredCalls.push(call);
      return;
    }
    if (!batch.seenIds.has(call.id)) {
      batch.seenIds.add(call.id);
      batch.calls.push(call);
    }
    if (this.trySettleBatchImmediately(batch)) {
      return;
    }
    const now = Date.now();
    if (!batch.firstCaptureAt) {
      batch.firstCaptureAt = now;
    }
    if (batch.timer) {
      clearTimeout(batch.timer);
    }
    const elapsed = now - batch.firstCaptureAt;
    const remainingCap = Math.max(0, batch.maxCoalesceMs - elapsed);
    const delay = Math.min(batch.coalesceMs, remainingCap);
    batch.timer = setTimeout(() => {
      this.settleBatch(batch);
    }, delay);
    batch.timer.unref?.();
  }

  private trySettleBatchImmediately(batch: ActiveBatchWaiter): boolean {
    if (batch.settled || !batch.expectedCallIds || batch.expectedCallIds.size === 0) {
      return false;
    }
    for (const expectedId of batch.expectedCallIds) {
      if (!batch.seenIds.has(expectedId)) {
        return false;
      }
    }
    this.settleBatch(batch);
    return true;
  }

  private settleBatch(batch: ActiveBatchWaiter): void {
    if (batch.settled) return;
    batch.settled = true;
    if (batch.timer) {
      clearTimeout(batch.timer);
      batch.timer = undefined;
    }
    if (this.activeBatch === batch) {
      this.activeBatch = undefined;
    }
    batch.resolve([...batch.calls]);
  }

  private flushHeldResponders(): void {
    while (this.heldResponders.length > 0) {
      const responder = this.heldResponders.shift();
      responder?.respond();
    }
  }
}

function normalizeInputSchema(parameters: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!parameters || typeof parameters !== 'object' || Array.isArray(parameters)) {
    return { type: 'object', properties: {} };
  }
  if (!parameters.type) {
    return { type: 'object', properties: {}, ...parameters };
  }
  return parameters;
}

export function serializeToolArguments(args: unknown): string {
  if (typeof args === 'string') {
    const trimmed = args.trim();
    if (!trimmed) return '{}';
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return JSON.stringify(parsed);
      }
      return JSON.stringify({ value: parsed });
    } catch {
      return JSON.stringify({ raw: args });
    }
  }
  if (args && typeof args === 'object' && !Array.isArray(args)) {
    return JSON.stringify(args);
  }
  if (args === undefined || args === null) {
    return '{}';
  }
  return JSON.stringify({ value: args });
}

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return Boolean(val && typeof val === 'object' && !Array.isArray(val));
}

function sendJson(res: ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(payload),
  });
  res.end(payload);
}

function readRawBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk) => chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)));
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}
