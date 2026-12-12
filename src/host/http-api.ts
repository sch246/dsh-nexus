import type { IncomingMessage, ServerResponse } from 'node:http';
import type { CliProviderRegistry } from '../providers/cli-llm-adapter.js';
import { SmokeTestRequestSchema, getCatalogEntryByProviderId } from '../shared/types.js';

export const API_PREFIX = '/api/dsh-nexus';
const MAX_BODY_BYTES = 1024 * 1024;

export interface WebServerLike {
  register(route: {
    kind: 'exact' | 'prefix';
    path: string;
    auth?: 'anonymous' | 'required' | 'deny';
    handler: (req: IncomingMessage, res: ServerResponse) => void | Promise<void>;
  }): () => void;
}

export function createNexusHttpHandler(registry: CliProviderRegistry) {
  return async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    let subPath = url.pathname;
    if (subPath === API_PREFIX) {
      subPath = '/';
    } else if (subPath.startsWith(`${API_PREFIX}/`)) {
      subPath = subPath.slice(API_PREFIX.length);
    }

    const method = (req.method ?? 'GET').toUpperCase();

    if (subPath === '/status' && method === 'GET') {
      sendJson(res, 200, registry.getStatus());
      return;
    }

    if (subPath === '/quota' && method === 'GET') {
      const requestedProviderRaw = url.searchParams.get('providerId')?.trim();
      const requestedProvider = requestedProviderRaw ? requestedProviderRaw : undefined;
      if (requestedProvider !== undefined && !getCatalogEntryByProviderId(requestedProvider)) {
        sendJson(res, 400, { error: `Unknown providerId: ${requestedProvider}` });
        return;
      }
      const refreshRaw = url.searchParams.get('refresh')?.trim().toLowerCase();
      const forceRefresh = refreshRaw === '1' || refreshRaw === 'true';
      try {
        const quota = await registry.getQuota(
          requestedProvider as 'codex-cli' | 'claude-cli' | 'agy-cli' | undefined,
          forceRefresh,
        );
        sendJson(res, 200, quota);
      } catch (err) {
        sendJson(res, 500, {
          error: err instanceof Error ? err.message : String(err),
        });
      }
      return;
    }

    if (subPath === '/config' && method === 'PUT') {
      const body = await readJsonBody(req, res);
      if (body === undefined) return;
      try {
        const status = await registry.updateConfig(body);
        sendJson(res, 200, status);
      } catch (err) {
        sendJson(res, 400, {
          error: err instanceof Error ? err.message : String(err),
        });
      }
      return;
    }

    if (subPath === '/refresh' && method === 'POST') {
      const raw = await readOptionalJsonBody(req, res);
      if (raw === INVALID_JSON_BODY) return;
      const requestedProvider =
        raw && typeof raw === 'object' && !Array.isArray(raw) && typeof (raw as Record<string, unknown>).providerId === 'string'
          ? (raw as Record<string, unknown>).providerId as string
          : undefined;
      if (requestedProvider !== undefined && !getCatalogEntryByProviderId(requestedProvider)) {
        sendJson(res, 400, { error: `Unknown providerId: ${requestedProvider}` });
        return;
      }
      const status = await registry.refresh(requestedProvider as 'codex-cli' | 'claude-cli' | 'agy-cli' | undefined);
      sendJson(res, 200, status);
      return;
    }

    if (subPath === '/test' && method === 'POST') {
      const body = await readJsonBody(req, res);
      if (body === undefined) return;
      const parsed = SmokeTestRequestSchema.safeParse(body);
      if (!parsed.success) {
        sendJson(res, 400, { error: parsed.error.issues.map((i) => i.message).join('; ') || 'Invalid smoke test request' });
        return;
      }
      const result = await registry.smokeTest(parsed.data);
      sendJson(res, 200, result);
      return;
    }

    sendJson(res, 404, { error: `Not found: ${method} ${subPath}` });
  };
}

export function registerNexusHttpApi(webServer: WebServerLike, registry: CliProviderRegistry): () => void {
  return webServer.register({
    kind: 'prefix',
    path: API_PREFIX,
    auth: 'required',
    handler: createNexusHttpHandler(registry),
  });
}

const INVALID_JSON_BODY = Symbol('INVALID_JSON_BODY');

async function readOptionalJsonBody(
  req: IncomingMessage,
  res: ServerResponse,
): Promise<unknown | typeof INVALID_JSON_BODY> {
  let raw: string;
  try {
    raw = await readBodyString(req);
  } catch (err) {
    sendJson(res, 413, { error: err instanceof Error ? err.message : String(err) });
    return INVALID_JSON_BODY;
  }
  if (!raw.trim()) return undefined;
  try {
    return JSON.parse(raw);
  } catch {
    sendJson(res, 400, { error: 'Invalid JSON request body' });
    return INVALID_JSON_BODY;
  }
}

async function readJsonBody(req: IncomingMessage, res: ServerResponse): Promise<unknown | undefined> {
  let raw: string;
  try {
    raw = await readBodyString(req);
  } catch (err) {
    sendJson(res, 413, { error: err instanceof Error ? err.message : String(err) });
    return undefined;
  }
  if (!raw.trim()) {
    sendJson(res, 400, { error: 'Empty JSON request body' });
    return undefined;
  }
  try {
    return JSON.parse(raw);
  } catch {
    sendJson(res, 400, { error: 'Invalid JSON request body' });
    return undefined;
  }
}

function readBodyString(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let bytes = 0;
    req.on('data', (chunk) => {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      bytes += buf.length;
      if (bytes > MAX_BODY_BYTES) {
        reject(new Error('Request body exceeds 1MB limit'));
        req.destroy();
        return;
      }
      chunks.push(buf);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function sendJson(res: ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(payload),
  });
  res.end(payload);
}
