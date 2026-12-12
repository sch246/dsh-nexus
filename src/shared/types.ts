import { z } from 'zod';

export const PACKAGE_NAME = '@dsh-plugin/dsh-nexus' as const;

export type CliKind = 'codex' | 'claude' | 'agy';

export type CliProviderId = 'codex-cli' | 'claude-cli' | 'agy-cli';

export const CLI_PROVIDER_CATALOG: readonly {
  readonly kind: CliKind;
  readonly providerId: CliProviderId;
  readonly displayName: string;
  readonly defaultCommand: string;
}[] = [
  {
    kind: 'codex',
    providerId: 'codex-cli',
    displayName: 'Codex CLI',
    defaultCommand: 'codex',
  },
  {
    kind: 'claude',
    providerId: 'claude-cli',
    displayName: 'Claude Code CLI',
    defaultCommand: 'claude',
  },
  {
    kind: 'agy',
    providerId: 'agy-cli',
    displayName: 'Antigravity CLI',
    defaultCommand: 'agy',
  },
] as const;

export function getCatalogEntryByKind(kind: CliKind) {
  return CLI_PROVIDER_CATALOG.find((entry) => entry.kind === kind)!;
}

export function getCatalogEntryByProviderId(providerId: string) {
  return CLI_PROVIDER_CATALOG.find((entry) => entry.providerId === providerId);
}

export const CodexProviderConfigSchema = z.object({
  enabled: z.boolean().default(true),
  binPath: z.string().default(''),
});

export const ClaudeProviderConfigSchema = z.object({
  enabled: z.boolean().default(true),
  binPath: z.string().default(''),
});

export const AgyProviderConfigSchema = z.object({
  enabled: z.boolean().default(true),
  binPath: z.string().default(''),
  envJson: z.string().default(''),
});

export const NexusProvidersConfigSchema = z.object({
  providers: z
    .object({
      codex: CodexProviderConfigSchema.default({ enabled: true, binPath: '' }),
      claude: ClaudeProviderConfigSchema.default({ enabled: true, binPath: '' }),
      agy: AgyProviderConfigSchema.default({ enabled: true, binPath: '', envJson: '' }),
    })
    .default({
      codex: { enabled: true, binPath: '' },
      claude: { enabled: true, binPath: '' },
      agy: { enabled: true, binPath: '', envJson: '' },
    }),
  requestTimeoutMs: z.number().int().min(10_000).max(1_800_000).default(300_000),
});

export type CodexProviderConfig = z.infer<typeof CodexProviderConfigSchema>;
export type ClaudeProviderConfig = z.infer<typeof ClaudeProviderConfigSchema>;
export type AgyProviderConfig = z.infer<typeof AgyProviderConfigSchema>;
export type NexusProvidersConfig = z.infer<typeof NexusProvidersConfigSchema>;

export const DEFAULT_PROVIDERS_CONFIG: NexusProvidersConfig = NexusProvidersConfigSchema.parse({});

export function normalizeProvidersConfig(input: unknown): NexusProvidersConfig {
  const parsed = NexusProvidersConfigSchema.parse(input ?? {});
  return {
    providers: {
      codex: {
        enabled: parsed.providers.codex.enabled,
        binPath: parsed.providers.codex.binPath.trim(),
      },
      claude: {
        enabled: parsed.providers.claude.enabled,
        binPath: parsed.providers.claude.binPath.trim(),
      },
      agy: {
        enabled: parsed.providers.agy.enabled,
        binPath: parsed.providers.agy.binPath.trim(),
        envJson: parsed.providers.agy.envJson.trim(),
      },
    },
    requestTimeoutMs: parsed.requestTimeoutMs,
  };
}

export function parseEnvJsonOverride(
  raw: string,
): { ok: true; env: Record<string, string> } | { ok: false; error: string } {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { ok: true, env: {} };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    return {
      ok: false,
      error: `环境变量 JSON 解析失败：${err instanceof Error ? err.message : String(err)}`,
    };
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { ok: false, error: '环境变量 JSON 必须是键值对对象，例如 {"KEY":"VALUE"}。' };
  }
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(parsed)) {
    if (!k.trim()) continue;
    if (typeof v !== 'string') {
      return { ok: false, error: `环境变量 ${k} 的值必须是字符串。` };
    }
    out[k.trim()] = v;
  }
  return { ok: true, env: out };
}

export interface DiscoveredReasoningEffort {
  id: string;
  name?: string;
  description?: string;
}

export interface DiscoveredCliModel {
  id: string;
  name: string;
  description?: string;
  isDefault?: boolean;
  contextWindow?: number;
  inputModalities?: ('text' | 'image')[];
  reasoningEfforts?: string[];
  reasoningEffortOptions?: DiscoveredReasoningEffort[];
  defaultReasoningEffort?: string;
}

export interface CliProviderStatus {
  providerId: CliProviderId;
  kind: CliKind;
  displayName: string;
  enabled: boolean;
  registered: boolean;
  installed: boolean;
  version?: string;
  executable?: string;
  error?: string;
  models: DiscoveredCliModel[];
  lastProbedAt?: number;
}

export interface NexusStatusResponse {
  config: NexusProvidersConfig;
  providers: CliProviderStatus[];
}

export const SmokeTestRequestSchema = z.object({
  providerId: z.enum(['codex-cli', 'claude-cli', 'agy-cli']),
  model: z.string().trim().min(1),
  reasoningEffort: z.string().trim().min(1).optional(),
});

export type SmokeTestRequest = z.infer<typeof SmokeTestRequestSchema>;

export interface SmokeTestResponse {
  ok: boolean;
  latencyMs: number;
  replyPreview?: string;
  error?: string;
}

export type QuotaStatus =
  | 'ok'
  | 'unsupported'
  | 'unavailable'
  | 'auth_required'
  | 'error';

export interface QuotaBucket {
  id: string;
  name: string;
  description?: string;
  window?: string;
  windowDurationMins?: number;
  remainingPercent: number;
  usedPercent: number;
  resetTime?: string;
  resetsAtMs?: number;
}

export interface QuotaGroup {
  id: string;
  name: string;
  description?: string;
  buckets: QuotaBucket[];
}

export interface QuotaCreditsInfo {
  unlimited?: boolean;
  hasCredits?: boolean;
  balance?: string;
}

export interface ProviderQuotaSnapshot {
  providerId: CliProviderId;
  kind: CliKind;
  status: QuotaStatus;
  message?: string;
  plan?: string;
  authType?: string;
  credits?: QuotaCreditsInfo;
  groups: QuotaGroup[];
  fetchedAt: number;
  cached?: boolean;
}

export interface NexusQuotaResponse {
  providers: ProviderQuotaSnapshot[];
  fetchedAt: number;
}

export interface ClaudeRateLimitWindowObservation {
  id?: string;
  name?: string;
  window?: string;
  windowDurationMins?: number;
  window_duration_mins?: number;
  utilization?: number;
  usedPercent?: number;
  used_percent?: number;
  remainingPercent?: number;
  remaining_percent?: number;
  resetsAt?: number | string;
  resets_at?: number | string;
}

export interface ClaudeRateLimitInfoPayload {
  observedAt?: number;
  observed_at?: number;
  status?: string;
  message?: string;
  rateLimitType?: string;
  rate_limit_type?: string;
  utilization?: number;
  usedPercent?: number;
  used_percent?: number;
  remainingPercent?: number;
  remaining_percent?: number;
  resetsAt?: number | string;
  resets_at?: number | string;
  windowDurationMins?: number;
  window_duration_mins?: number;
  unifiedWindows?: readonly ClaudeRateLimitWindowObservation[];
  unified_windows?: readonly ClaudeRateLimitWindowObservation[];
}

export interface ClaudeRateLimitObservation extends ClaudeRateLimitInfoPayload {
  type?: string;
  session_id?: string;
  rate_limit_info?: ClaudeRateLimitInfoPayload;
}
