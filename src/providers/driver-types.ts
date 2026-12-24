import type { ChildProcess } from 'node:child_process';
import type { DiscoveredCliModel } from '../shared/types.js';
import type { AttachmentStoreLike } from './dsh-llm-types.js';
import type { CliSessionManager } from './session-manager.js';

export interface DriverTurnContext {
  readonly sessionManager?: CliSessionManager;
  readonly logSession?: (message: string) => void;
  readonly logWarn?: (message: string) => void;
  readonly attachments?: AttachmentStoreLike;
  readonly onClaudeRateLimit?: (event: Record<string, unknown>) => void;
}

export interface CliProbeResult {
  readonly installed: boolean;
  readonly version?: string;
  readonly executable?: string;
  readonly error?: string;
  readonly supportsImageInput?: boolean;
  readonly defaultContextWindow?: number;
  readonly models: readonly DiscoveredCliModel[];
}

export function extractFirstLine(stdout: string, stderr: string): string | undefined {
  const combined = `${stdout}\n${stderr}`;
  for (const raw of combined.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (trimmed) return trimmed;
  }
  return undefined;
}

export async function terminateChildProcess(child: ChildProcess | undefined): Promise<void> {
  if (!child) return;
  try {
    child.stdin?.end();
  } catch {
    // ignore stdin close errors
  }
  if (child.exitCode !== null || child.signalCode !== null) {
    return;
  }
  await new Promise<void>((resolveExit) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(killTimer);
      child.removeListener('exit', finish);
      child.removeListener('error', finish);
      resolveExit();
    };
    const killTimer = setTimeout(() => {
      try {
        if (child.exitCode === null) {
          child.kill('SIGKILL');
        }
      } catch {
        // ignore kill errors
      }
      finish();
    }, 500);
    killTimer.unref?.();

    child.once('exit', finish);
    child.once('error', finish);
    try {
      child.kill('SIGTERM');
    } catch {
      finish();
    }
  });
}

export function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

export function pickStr(...values: unknown[]): string | undefined {
  for (const val of values) {
    if (typeof val === 'string' && val.trim()) {
      return val.trim();
    }
  }
  return undefined;
}

export function pickPositiveInt(...values: unknown[]): number | undefined {
  for (const val of values) {
    if (typeof val === 'number' && Number.isInteger(val) && val > 0) {
      return val;
    }
  }
  return undefined;
}
