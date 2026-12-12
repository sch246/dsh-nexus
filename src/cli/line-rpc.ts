import { createInterface } from 'node:readline';
import type { Readable, Writable } from 'node:stream';

export interface JsonRpcMessage {
  jsonrpc?: '2.0';
  id?: string | number;
  method?: string;
  params?: Record<string, unknown>;
  result?: unknown;
  error?: { code: number; message: string; data?: unknown };
}

/**
 * 双向 JSON-RPC over stdio 行通信通道。
 * 支持并发请求匹配、超时控制、服务端主动通知及反向请求响应。
 */
export class LineRpcChannel {
  private nextId = 1;
  private closed = false;
  private readonly pending = new Map<
    string | number,
    { resolve: (value: unknown) => void; reject: (err: Error) => void; timer: NodeJS.Timeout }
  >();
  private readonly rl: ReturnType<typeof createInterface>;

  constructor(
    stdout: Readable,
    private readonly stdin: Writable,
    private readonly onMessage: (msg: JsonRpcMessage) => void,
    private readonly onParseError: (error: Error, rawLine: string) => void,
  ) {
    this.rl = createInterface({ input: stdout, crlfDelay: Infinity });
    this.rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let parsed: unknown;
      try {
        parsed = JSON.parse(trimmed);
      } catch (err) {
        this.onParseError(err instanceof Error ? err : new Error(String(err)), trimmed);
        return;
      }
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        return;
      }
      const message = parsed as JsonRpcMessage;
      if (message.id !== undefined && message.method === undefined) {
        const entry = this.pending.get(message.id);
        if (entry) {
          this.pending.delete(message.id);
          clearTimeout(entry.timer);
          if (message.error) {
            entry.reject(new Error(`RPC error (${message.error.code}): ${message.error.message}`));
          } else {
            entry.resolve(message.result);
          }
          return;
        }
      }
      this.onMessage(message);
    });
    this.rl.on('close', () => {
      this.close(new Error('JSON-RPC stdout 流已关闭'));
    });
  }

  request<T = Record<string, unknown>>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = 30_000,
  ): Promise<T> {
    if (this.closed) {
      return Promise.reject(new Error(`RPC 通道已关闭，无法调用 ${method}`));
    }
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.delete(id)) {
          reject(new Error(`RPC 请求超时 (${timeoutMs}ms): ${method}`));
        }
      }, timeoutMs);
      timer.unref?.();
      this.pending.set(id, {
        resolve: resolve as (value: unknown) => void,
        reject,
        timer,
      });
      this.write({ jsonrpc: '2.0', id, method, params });
    });
  }

  notify(method: string, params: Record<string, unknown> = {}): void {
    this.write({ jsonrpc: '2.0', method, params });
  }

  replyResult(id: string | number, result: unknown): void {
    this.write({ jsonrpc: '2.0', id, result });
  }

  replyError(id: string | number, code: number, message: string): void {
    this.write({ jsonrpc: '2.0', id, error: { code, message } });
  }

  write(payload: Record<string, unknown>): void {
    if (this.closed || this.stdin.destroyed) return;
    this.stdin.write(`${JSON.stringify(payload)}\n`);
  }

  close(reason = new Error('JSON-RPC 通道已关闭')): void {
    if (this.closed) return;
    this.closed = true;
    for (const [id, entry] of this.pending) {
      clearTimeout(entry.timer);
      entry.reject(reason);
      this.pending.delete(id);
    }
    this.rl.close();
  }
}

/** 轻量环形 stderr 缓冲区，便于外部进程崩溃时向会话汇报诊断尾部。 */
export class TailRingBuffer {
  private readonly lines: string[] = [];

  constructor(private readonly maxLines = 40) {}

  pushChunk(chunk: Buffer | string): void {
    const text = typeof chunk === 'string' ? chunk : chunk.toString('utf8');
    for (const line of text.split(/\r?\n/)) {
      if (!line.trim()) continue;
      this.lines.push(line);
      if (this.lines.length > this.maxLines) {
        this.lines.shift();
      }
    }
  }

  summary(): string {
    return this.lines.join('\n');
  }
}
