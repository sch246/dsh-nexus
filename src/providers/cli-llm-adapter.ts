import {
  CLI_PROVIDER_CATALOG,
  DEFAULT_PROVIDERS_CONFIG,
  getCatalogEntryByKind,
  getCatalogEntryByProviderId,
  normalizeProvidersConfig,
  type CliKind,
  type CliProviderId,
  type CliProviderStatus,
  type ClaudeRateLimitObservation,
  type DiscoveredCliModel,
  type NexusProvidersConfig,
  type NexusQuotaResponse,
  type NexusStatusResponse,
  type ProviderQuotaSnapshot,
  type SmokeTestRequest,
  type SmokeTestResponse,
} from '../shared/types.js';
import type { ConfigStore } from '../host/config-store.js';
import { probeAgyCli, reclaimAgyNativeConversations, runAgyStreamTurn } from './agy-driver.js';
import { probeClaudeCli, runClaudeStreamTurn } from './claude-driver.js';
import { probeCodexCli, runCodexStreamTurn } from './codex-driver.js';
import type { CliProbeResult, DriverTurnContext } from './driver-types.js';
import { ProviderQuotaService, createUnavailableQuotaSnapshot } from './quota-service.js';
import { CliSessionManager, type CliSessionManagerOptions } from './session-manager.js';
import {
  createLlmFailureError,
  type AdapterRegistrationHandle,
  type AttachmentStoreLike,
  type GenerateOptions,
  type LlmAdapterLike,
  type LlmModelInfo,
  type LlmProviderInfo,
  type LlmReasoningEffortInfo,
  type LlmResolvedModelInfo,
  type LlmRuntimeLike,
  type ModelModality,
  type PreparedAdapterCall,
  type StreamChunk,
} from './dsh-llm-types.js';
import { DEFAULT_IMAGE_MAX_BYTES, DEFAULT_IMAGE_MAX_DIMENSION } from './image-loader.js';
import { StreamChunkChannel } from './stream-emitter.js';

const DEFAULT_CACHE_TTL_MS = 5 * 60_000;
const DEFAULT_CONTEXT_WINDOW = 200_000;

export interface CliDriverFns {
  probeCodex(binPath?: string): Promise<CliProbeResult>;
  probeClaude(binPath?: string): Promise<CliProbeResult>;
  probeAgy(binPath?: string, envJson?: string): Promise<CliProbeResult>;
  runCodexTurn(
    options: GenerateOptions,
    binPath: string | undefined,
    timeoutMs: number,
    emitter: StreamChunkChannel,
    turnContext?: DriverTurnContext,
  ): Promise<void>;
  runClaudeTurn(
    options: GenerateOptions,
    binPath: string | undefined,
    timeoutMs: number,
    emitter: StreamChunkChannel,
    turnContext?: DriverTurnContext,
  ): Promise<void>;
  runAgyTurn(
    options: GenerateOptions,
    binPath: string | undefined,
    envJson: string | undefined,
    timeoutMs: number,
    emitter: StreamChunkChannel,
    turnContext?: DriverTurnContext,
  ): Promise<void>;
}

const DEFAULT_DRIVERS: CliDriverFns = {
  probeCodex: probeCodexCli,
  probeClaude: probeClaudeCli,
  probeAgy: probeAgyCli,
  runCodexTurn: runCodexStreamTurn,
  runClaudeTurn: runClaudeStreamTurn,
  runAgyTurn: runAgyStreamTurn,
};

interface CachedProbe {
  readonly signature: string;
  readonly probedAt: number;
  readonly result: CliProbeResult;
}

export interface CliProviderRegistryOptions {
  llm: LlmRuntimeLike;
  configStore: ConfigStore;
  drivers?: Partial<CliDriverFns>;
  quotaService?: ProviderQuotaService;
  cacheTtlMs?: number;
  sessionManager?: CliSessionManager;
  sessionManagerOptions?: CliSessionManagerOptions;
  getAttachments?: () => AttachmentStoreLike | undefined;
  onClaudeRateLimit?: (event: Record<string, unknown>) => void;
  log?: { info?(msg: string): void; warn(msg: string): void; error(msg: string, err?: unknown): void };
}

export class CliLlmAdapter implements LlmAdapterLike {
  constructor(private readonly registry: CliProviderRegistry) {}

  providerInfo(provider: string): LlmProviderInfo {
    const entry = getCatalogEntryByProviderId(provider);
    return {
      id: provider,
      name: entry?.displayName ?? provider,
    };
  }

  providerRetryPolicy(_provider: string): undefined {
    return undefined;
  }

  imageRequestPricing(_provider: string, _model: string): undefined {
    return undefined;
  }

  imageRequestTarget(
    _provider: string,
    _model: string,
    image: { width: number; height: number; bytes: number },
  ) {
    const targetBytes = Math.min(Math.max(1, image.bytes), DEFAULT_IMAGE_MAX_BYTES);
    return {
      width: Math.min(Math.max(1, image.width), DEFAULT_IMAGE_MAX_DIMENSION),
      height: Math.min(Math.max(1, image.height), DEFAULT_IMAGE_MAX_DIMENSION),
      maxBytes: DEFAULT_IMAGE_MAX_BYTES,
      maxImageBytes: DEFAULT_IMAGE_MAX_BYTES,
      imageTargetBytes: targetBytes,
    };
  }

  async listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    const entry = getCatalogEntryByProviderId(provider);
    if (!entry) return [];
    const probe = await this.registry.ensureProbed(entry.kind);
    if (!probe.installed) return [];

    const seen = new Set<string>();
    const out: LlmModelInfo[] = [];
    for (const model of probe.models) {
      const id = model.id.trim();
      if (!id || seen.has(id)) continue;
      seen.add(id);
      const name = model.name.trim() || id;
      out.push({
        provider: entry.providerId,
        id,
        name,
        ...(model.description?.trim() ? { description: model.description.trim() } : {}),
        inputModalities: resolveInputModalities(model, probe.supportsImageInput),
      });
    }
    return out;
  }

  async resolveModel(provider: string, model: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo> {
    if (signal?.aborted) {
      throw createLlmFailureError('ABORTED', 'Model resolution aborted');
    }
    const entry = getCatalogEntryByProviderId(provider);
    if (!entry) {
      return {
        provider,
        id: model,
        name: model,
        inputModalities: ['text'],
      };
    }

    const probe = await raceSignal(this.registry.ensureProbed(entry.kind), signal);
    const matched = probe.models.find((m) => m.id === model);
    return toResolvedModelInfo(entry.providerId, model, matched, {
      supportsImageInput: probe.supportsImageInput,
      defaultContextWindow: probe.defaultContextWindow,
    });
  }

  async prepareCall(provider: string, model: string, signal?: AbortSignal): Promise<PreparedAdapterCall> {
    if (signal?.aborted) {
      throw createLlmFailureError('ABORTED', 'Call preparation aborted');
    }
    const configSnapshot = this.registry.getConfigSnapshot();
    const resolvedModel = await this.resolveModel(provider, model, signal);
    return {
      model: resolvedModel,
      stream: (options: GenerateOptions) => this.streamWithConfig(options, configSnapshot),
    };
  }

  stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    return this.streamWithConfig(options, this.registry.getConfigSnapshot());
  }

  private streamWithConfig(options: GenerateOptions, configSnapshot: NexusProvidersConfig): AsyncIterable<StreamChunk> {
    const channel = new StreamChunkChannel();
    const entry = getCatalogEntryByProviderId(options.provider);
    if (!entry) {
      channel.finishError('NO_ADAPTER', `Unknown provider route: ${options.provider}`);
      return channel;
    }

    void this.registry.dispatchTurn(entry.kind, options, configSnapshot, channel);
    return channel;
  }
}

export class CliProviderRegistry {
  private readonly drivers: CliDriverFns;
  private readonly quotaService: ProviderQuotaService;
  private readonly cacheTtlMs: number;
  private readonly log: { info?(msg: string): void; warn(msg: string): void; error(msg: string, err?: unknown): void };
  private readonly adapter: CliLlmAdapter;
  private readonly sessionManager: CliSessionManager;
  private readonly ownsSessionManager: boolean;
  private readonly pendingReclaimIds = new Set<string>();
  private reclaimTimer: NodeJS.Timeout | undefined;
  private reclaimChain: Promise<void> = Promise.resolve();

  private config: NexusProvidersConfig = DEFAULT_PROVIDERS_CONFIG;
  private readonly probes = new Map<CliKind, CachedProbe>();
  private readonly inFlightProbes = new Map<CliKind, Promise<CliProbeResult>>();
  private registration: AdapterRegistrationHandle | undefined;
  private registeredProviders: CliProviderId[] = [];
  private initialized = false;
  private disposed = false;

  constructor(private readonly options: CliProviderRegistryOptions) {
    this.drivers = { ...DEFAULT_DRIVERS, ...options.drivers };
    this.quotaService = options.quotaService ?? new ProviderQuotaService();
    this.cacheTtlMs = options.cacheTtlMs ?? DEFAULT_CACHE_TTL_MS;
    this.log = options.log ?? {
      warn: (msg) => console.warn(`[dsh-nexus] ${msg}`),
      error: (msg, err) => console.error(`[dsh-nexus] ${msg}`, err),
    };
    this.adapter = new CliLlmAdapter(this);
    if (options.sessionManager) {
      this.sessionManager = options.sessionManager;
      this.ownsSessionManager = false;
    } else {
      this.sessionManager = new CliSessionManager(options.sessionManagerOptions);
      this.ownsSessionManager = true;
      if (!options.sessionManagerOptions?.onReclaimAgyNativeSessions && !options.drivers?.runAgyTurn) {
        this.sessionManager.setAgyReclaimHandler((ids) => this.enqueueAgyReclaim(ids));
      }
    }
  }

  getSessionManager(): CliSessionManager {
    return this.sessionManager;
  }

  async initialize(): Promise<void> {
    if (this.disposed || this.initialized) return;
    this.config = await this.options.configStore.load();
    await Promise.all([
      this.sessionManager.agyResumeStore.ensureLoaded(),
      this.sessionManager.agyPrefixes.ensureLoaded(),
    ]);
    await this.refresh();
    this.initialized = true;
  }

  private enqueueAgyReclaim(ids: readonly string[]): void {
    if (this.disposed || ids.length === 0) return;
    for (const id of ids) {
      if (id.trim()) this.pendingReclaimIds.add(id.trim());
    }
    if (this.reclaimTimer || this.pendingReclaimIds.size === 0) return;
    this.reclaimTimer = setTimeout(() => {
      this.reclaimTimer = undefined;
      if (this.disposed || this.pendingReclaimIds.size === 0) return;
      const batch = [...this.pendingReclaimIds];
      this.pendingReclaimIds.clear();
      const agyCfg = this.config.providers.agy;
      this.reclaimChain = this.reclaimChain
        .catch(() => undefined)
        .then(() =>
          reclaimAgyNativeConversations(batch, agyCfg.binPath || undefined, agyCfg.envJson || '', this.log),
        );
    }, 500);
    this.reclaimTimer.unref?.();
  }

  getConfigSnapshot(): NexusProvidersConfig {
    return structuredClone(this.config);
  }

  getAdapter(): CliLlmAdapter {
    return this.adapter;
  }

  getRegisteredProviders(): CliProviderId[] {
    return [...this.registeredProviders];
  }

  getQuotaService(): ProviderQuotaService {
    return this.quotaService;
  }

  recordClaudeRateLimitObservation(observation: ClaudeRateLimitObservation): ProviderQuotaSnapshot {
    return this.quotaService.recordClaudeRateLimitObservation(observation);
  }

  async getQuota(providerId?: CliProviderId, forceRefresh = false): Promise<NexusQuotaResponse> {
    const targets = providerId
      ? (() => {
          const entry = getCatalogEntryByProviderId(providerId);
          if (!entry) {
            throw new Error(`Unknown providerId: ${providerId}`);
          }
          return [entry];
        })()
      : [...CLI_PROVIDER_CATALOG];

    const configSnap = this.config;
    const providers = await Promise.all(
      targets.map(async (entry): Promise<ProviderQuotaSnapshot> => {
        const cachedProbeEntry = this.probes.get(entry.kind);
        const currentSig = this.signatureFor(entry.kind, configSnap);
        const cachedProbe = cachedProbeEntry?.signature === currentSig ? cachedProbeEntry.result : undefined;
        if (entry.kind !== 'claude' && cachedProbe && !cachedProbe.installed) {
          return createUnavailableQuotaSnapshot(
            entry.kind,
            cachedProbe.error || `${entry.displayName} 未检测到可用 CLI`,
          );
        }

        const target =
          entry.kind === 'agy'
            ? {
                binPath: configSnap.providers.agy.binPath || undefined,
                envJson: configSnap.providers.agy.envJson || '',
              }
            : {
                binPath: configSnap.providers[entry.kind].binPath || undefined,
              };

        return this.quotaService.getProviderQuota(entry.kind, target, { forceRefresh });
      }),
    );

    return {
      providers,
      fetchedAt: Date.now(),
    };
  }

  async ensureProbed(kind: CliKind, forceRefresh = false): Promise<CliProbeResult> {
    const sig = this.signatureFor(kind, this.config);
    const cached = this.probes.get(kind);
    const now = Date.now();
    if (
      !forceRefresh
      && cached
      && cached.signature === sig
      && now - cached.probedAt < this.cacheTtlMs
    ) {
      return cached.result;
    }

    const existing = this.inFlightProbes.get(kind);
    if (!forceRefresh && existing) {
      return existing;
    }

    const configSnap = this.config;
    const probePromise = (async (): Promise<CliProbeResult> => {
      let result: CliProbeResult;
      try {
        if (kind === 'codex') {
          result = await this.drivers.probeCodex(configSnap.providers.codex.binPath || undefined);
        } else if (kind === 'claude') {
          result = await this.drivers.probeClaude(configSnap.providers.claude.binPath || undefined);
        } else {
          result = await this.drivers.probeAgy(
            configSnap.providers.agy.binPath || undefined,
            configSnap.providers.agy.envJson || '',
          );
        }
      } catch (err) {
        result = {
          installed: false,
          error: err instanceof Error ? err.message : String(err),
          models: [],
        };
      }
      if (!this.disposed && this.signatureFor(kind, this.config) === sig) {
        this.probes.set(kind, {
          signature: sig,
          probedAt: Date.now(),
          result,
        });
      }
      return result;
    })();

    this.inFlightProbes.set(kind, probePromise);
    try {
      return await probePromise;
    } finally {
      if (this.inFlightProbes.get(kind) === probePromise) {
        this.inFlightProbes.delete(kind);
      }
    }
  }

  async refresh(providerId?: CliProviderId): Promise<NexusStatusResponse> {
    if (providerId) {
      const entry = getCatalogEntryByProviderId(providerId);
      if (entry) {
        await this.ensureProbed(entry.kind, true);
      }
    } else {
      await Promise.all([
        this.ensureProbed('codex', true),
        this.ensureProbed('claude', true),
        this.ensureProbed('agy', true),
      ]);
    }
    this.syncRegistration();
    return this.getStatus();
  }

  async updateConfig(nextRaw: unknown): Promise<NexusStatusResponse> {
    const nextConfig = normalizeProvidersConfig(nextRaw);
    await this.options.configStore.save(nextConfig);

    const prevConfig = this.config;
    this.config = nextConfig;

    const refreshTargets: CliKind[] = [];
    for (const entry of CLI_PROVIDER_CATALOG) {
      const signatureChanged =
        this.signatureFor(entry.kind, prevConfig) !== this.signatureFor(entry.kind, nextConfig);
      const disabledNow = this.isEnabled(entry.kind, prevConfig) && !this.isEnabled(entry.kind, nextConfig);
      if (signatureChanged) {
        refreshTargets.push(entry.kind);
      }
      if (signatureChanged || disabledNow) {
        await this.sessionManager.invalidateByKind(entry.kind);
      }
    }

    if (refreshTargets.length > 0) {
      for (const kind of refreshTargets) {
        this.quotaService.clearCache(kind);
        if (kind === 'claude') {
          this.quotaService.clearClaudeObservation();
        }
      }
      await Promise.all(refreshTargets.map((kind) => this.ensureProbed(kind, true)));
    }
    this.syncRegistration();
    return this.getStatus();
  }

  getStatus(): NexusStatusResponse {
    const registeredSet = new Set<CliProviderId>(this.registeredProviders);
    const providers: CliProviderStatus[] = CLI_PROVIDER_CATALOG.map((entry) => {
      const enabled = this.isEnabled(entry.kind, this.config);
      const cached = this.probes.get(entry.kind);
      const probe = cached?.result;
      return {
        providerId: entry.providerId,
        kind: entry.kind,
        displayName: entry.displayName,
        enabled,
        registered: registeredSet.has(entry.providerId),
        installed: probe?.installed ?? false,
        ...(probe?.version ? { version: probe.version } : {}),
        ...(probe?.executable ? { executable: probe.executable } : {}),
        ...(probe?.error ? { error: probe.error } : {}),
        models: probe ? [...probe.models] : [],
        ...(cached?.probedAt ? { lastProbedAt: cached.probedAt } : {}),
      };
    });
    return {
      config: this.getConfigSnapshot(),
      providers,
    };
  }

  syncRegistration(): void {
    if (this.disposed) return;

    const activeProviders: CliProviderId[] = [];
    for (const entry of CLI_PROVIDER_CATALOG) {
      const enabled = this.isEnabled(entry.kind, this.config);
      const probe = this.probes.get(entry.kind)?.result;
      if (enabled && probe?.installed) {
        activeProviders.push(entry.providerId);
      }
    }

    if (!this.registration) {
      if (activeProviders.length === 0) {
        this.registeredProviders = [];
        return;
      }
      this.registration = this.options.llm.registerAdapter([...activeProviders], this.adapter);
      this.registeredProviders = [...activeProviders];
      return;
    }

    this.registration.replace([...activeProviders]);
    this.registeredProviders = [...activeProviders];
  }

  async dispatchTurn(
    kind: CliKind,
    options: GenerateOptions,
    configSnapshot: NexusProvidersConfig,
    emitter: StreamChunkChannel,
  ): Promise<void> {
    if (!this.isEnabled(kind, configSnapshot)) {
      emitter.finishError('NO_ADAPTER', `CLI provider ${kind} is currently disabled`);
      return;
    }
    // Live AGY discovery can create a session/new. Isolation must go directly to fork.
    const probe = options.execution?.mode === 'isolated' ? undefined : await this.ensureProbed(kind);
    if (probe && !probe.installed) {
      emitter.finishError(
        'NO_ADAPTER',
        probe.error || `Local CLI for ${kind} is not installed or unavailable`,
      );
      return;
    }

    const timeoutMs = configSnapshot.requestTimeoutMs;
    const attachments = this.options.getAttachments?.();
    const onClaudeRateLimit = (event: Record<string, unknown>): void => {
      try {
        this.quotaService.recordClaudeRateLimitObservation(event as ClaudeRateLimitObservation);
      } catch (err) {
        this.log.warn(`记录 Claude 限流观测失败: ${String(err)}`);
      }
      this.options.onClaudeRateLimit?.(event);
    };
    const turnContext: DriverTurnContext = {
      sessionManager: this.sessionManager,
      logSession: (message) => this.options.log?.info?.(message),
      logWarn: (message) => this.log.warn(message),
      ...(attachments ? { attachments } : {}),
      onClaudeRateLimit,
    };
    if (kind === 'codex') {
      await this.drivers.runCodexTurn(
        options,
        configSnapshot.providers.codex.binPath || undefined,
        timeoutMs,
        emitter,
        turnContext,
      );
      return;
    }
    if (kind === 'claude') {
      await this.drivers.runClaudeTurn(
        options,
        configSnapshot.providers.claude.binPath || undefined,
        timeoutMs,
        emitter,
        turnContext,
      );
      return;
    }
    await this.drivers.runAgyTurn(
      options,
      configSnapshot.providers.agy.binPath || undefined,
      configSnapshot.providers.agy.envJson || '',
      timeoutMs,
      emitter,
      turnContext,
    );
  }

  async smokeTest(req: SmokeTestRequest): Promise<SmokeTestResponse> {
    const entry = getCatalogEntryByProviderId(req.providerId);
    if (!entry) {
      return { ok: false, latencyMs: 0, error: `未知的提供方 ID：${req.providerId}` };
    }
    const probe = await this.ensureProbed(entry.kind);
    if (!probe.installed) {
      return {
        ok: false,
        latencyMs: 0,
        error: probe.error || `${entry.displayName} 未检测到可用 CLI`,
      };
    }

    const ac = new AbortController();
    const timeout = setTimeout(() => ac.abort(), 30_000);
    timeout.unref?.();
    const start = Date.now();
    let preview = '';
    try {
      const stream = this.adapter.stream({
        provider: req.providerId,
        model: req.model,
        ...(req.reasoningEffort ? { reasoningEffort: req.reasoningEffort } : {}),
        messages: [
          {
            role: 'user',
            content: 'Reply with a short OK confirmation only.',
          },
        ],
        signal: ac.signal,
      });

      let finishErrorMsg: string | undefined;
      for await (const chunk of stream) {
        if (chunk.type === 'text-delta') {
          preview += chunk.text;
        } else if (chunk.type === 'finish') {
          if (chunk.reason.kind === 'error' || chunk.reason.kind === 'aborted') {
            finishErrorMsg = chunk.reason.failure.message;
          }
        }
      }
      const latencyMs = Date.now() - start;
      if (finishErrorMsg) {
        return { ok: false, latencyMs, error: finishErrorMsg };
      }
      return {
        ok: true,
        latencyMs,
        replyPreview: preview.trim().slice(0, 200) || '(无文本返回)',
      };
    } catch (err) {
      return {
        ok: false,
        latencyMs: Date.now() - start,
        error: err instanceof Error ? err.message : String(err),
      };
    } finally {
      clearTimeout(timeout);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.reclaimTimer) {
      clearTimeout(this.reclaimTimer);
      this.reclaimTimer = undefined;
    }
    this.pendingReclaimIds.clear();
    if (this.ownsSessionManager) {
      void this.sessionManager.disposeAll().catch((err) => {
        this.log.warn(`清理 CLI 热会话失败: ${String(err)}`);
      });
    }
    this.quotaService.clearCache();
    this.quotaService.clearClaudeObservation();
    const reg = this.registration;
    this.registration = undefined;
    this.registeredProviders = [];
    if (reg) {
      try {
        reg();
      } catch (err) {
        this.log.warn(`注销 CLI LlmAdapter 失败: ${String(err)}`);
      }
    }
  }

  async disposeAsync(): Promise<void> {
    if (!this.disposed) {
      this.disposed = true;
      this.quotaService.clearCache();
      this.quotaService.clearClaudeObservation();
      const reg = this.registration;
      this.registration = undefined;
      this.registeredProviders = [];
      if (reg) {
        try {
          reg();
        } catch (err) {
          this.log.warn(`注销 CLI LlmAdapter 失败: ${String(err)}`);
        }
      }
    }
    if (this.ownsSessionManager) {
      await this.sessionManager.disposeAll();
    }
    this.quotaService.clearCache();
    this.quotaService.clearClaudeObservation();
  }

  private isEnabled(kind: CliKind, cfg: NexusProvidersConfig): boolean {
    return cfg.providers[kind].enabled;
  }

  private signatureFor(kind: CliKind, cfg: NexusProvidersConfig): string {
    if (kind === 'agy') {
      return JSON.stringify([cfg.providers.agy.binPath.trim(), cfg.providers.agy.envJson.trim()]);
    }
    return JSON.stringify([cfg.providers[kind].binPath.trim()]);
  }
}

export function toResolvedModelInfo(
  providerId: CliProviderId,
  modelId: string,
  discovered: DiscoveredCliModel | undefined,
  probeDefaults?: {
    readonly supportsImageInput?: boolean;
    readonly defaultContextWindow?: number;
  },
): LlmResolvedModelInfo {
  const name = discovered?.name?.trim() || modelId;
  const fallbackWindow =
    typeof probeDefaults?.defaultContextWindow === 'number'
    && Number.isInteger(probeDefaults.defaultContextWindow)
    && probeDefaults.defaultContextWindow > 0
      ? probeDefaults.defaultContextWindow
      : DEFAULT_CONTEXT_WINDOW;
  const contextWindow =
    typeof discovered?.contextWindow === 'number'
    && Number.isInteger(discovered.contextWindow)
    && discovered.contextWindow > 0
      ? discovered.contextWindow
      : fallbackWindow;

  const efforts = normalizeReasoningEfforts(discovered);
  const defaultEffortRaw = discovered?.defaultReasoningEffort?.trim();
  const validDefaultEffort =
    efforts.length > 0 && defaultEffortRaw && efforts.some((e) => e.id === defaultEffortRaw)
      ? defaultEffortRaw
      : undefined;

  return {
    provider: providerId,
    id: modelId,
    name,
    ...(discovered?.description?.trim() ? { description: discovered.description.trim() } : {}),
    context: { contextWindow },
    inputModalities: resolveInputModalities(discovered, probeDefaults?.supportsImageInput),
    ...(efforts.length > 0
      ? {
          reasoning: {
            efforts,
            ...(validDefaultEffort ? { defaultEffort: validDefaultEffort } : {}),
          },
        }
      : {}),
  };
}

function resolveInputModalities(
  discovered: DiscoveredCliModel | undefined,
  probeSupportsImage?: boolean,
): readonly ModelModality[] {
  if (Array.isArray(discovered?.inputModalities) && discovered.inputModalities.length > 0) {
    const out: ModelModality[] = [];
    for (const mod of discovered.inputModalities) {
      if ((mod === 'text' || mod === 'image') && !out.includes(mod)) {
        out.push(mod);
      }
    }
    if (!out.includes('text')) out.unshift('text');
    return out;
  }
  if (probeSupportsImage) {
    return ['text', 'image'];
  }
  return ['text'];
}

function normalizeReasoningEfforts(discovered: DiscoveredCliModel | undefined): LlmReasoningEffortInfo[] {
  if (!discovered) return [];
  const rawOptions: readonly { readonly id: string; readonly name?: string; readonly description?: string }[] =
    discovered.reasoningEffortOptions && discovered.reasoningEffortOptions.length > 0
      ? discovered.reasoningEffortOptions
      : (discovered.reasoningEfforts ?? []).map((id) => ({ id }));

  const seen = new Set<string>();
  const out: LlmReasoningEffortInfo[] = [];
  for (const opt of rawOptions) {
    const id = opt.id.trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const name = opt.name?.trim() || formatEffortLabel(id);
    const description = opt.description?.trim();
    out.push({
      id,
      name,
      ...(description ? { description } : {}),
    });
  }
  return out;
}

function formatEffortLabel(id: string): string {
  const lower = id.toLowerCase();
  if (lower === 'xhigh') return 'XHigh';
  if (lower === 'none' || lower === 'off') return id.charAt(0).toUpperCase() + id.slice(1).toLowerCase();
  return id.charAt(0).toUpperCase() + id.slice(1);
}

function raceSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) {
    return Promise.reject(createLlmFailureError('ABORTED', 'Operation aborted'));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => {
      reject(createLlmFailureError('ABORTED', 'Operation aborted'));
    };
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (val) => {
        signal.removeEventListener('abort', onAbort);
        resolve(val);
      },
      (err) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      },
    );
  });
}

export { getCatalogEntryByKind };
