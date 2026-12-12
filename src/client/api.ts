import type {
  CliProviderId,
  NexusProvidersConfig,
  NexusQuotaResponse,
  NexusStatusResponse,
  SmokeTestRequest,
  SmokeTestResponse,
} from '../shared/types.js';

const API_BASE = '/api/dsh-nexus';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    credentials: 'same-origin',
    ...init,
    headers: {
      ...(init?.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  });

  const text = await response.text();
  let data: unknown;
  if (text.trim()) {
    try {
      data = JSON.parse(text);
    } catch {
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${text.slice(0, 200)}`);
      }
      throw new Error(`接口返回了无效 JSON：${text.slice(0, 200)}`);
    }
  }

  if (!response.ok) {
    const errText =
      data && typeof data === 'object' && 'error' in data && typeof (data as { error?: unknown }).error === 'string'
        ? (data as { error: string }).error
        : `HTTP ${response.status} ${response.statusText}`;
    throw new Error(errText);
  }

  return data as T;
}

export function fetchNexusStatus(): Promise<NexusStatusResponse> {
  return requestJson<NexusStatusResponse>('/status', { method: 'GET' });
}

export function saveNexusConfig(config: NexusProvidersConfig): Promise<NexusStatusResponse> {
  return requestJson<NexusStatusResponse>('/config', {
    method: 'PUT',
    body: JSON.stringify(config),
  });
}

export function refreshNexusProviders(providerId?: CliProviderId): Promise<NexusStatusResponse> {
  return requestJson<NexusStatusResponse>('/refresh', {
    method: 'POST',
    body: JSON.stringify(providerId ? { providerId } : {}),
  });
}

export function runSmokeTest(req: SmokeTestRequest): Promise<SmokeTestResponse> {
  return requestJson<SmokeTestResponse>('/test', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function fetchNexusQuota(options?: {
  providerId?: CliProviderId;
  refresh?: boolean;
}): Promise<NexusQuotaResponse> {
  const params = new URLSearchParams();
  if (options?.providerId) {
    params.set('providerId', options.providerId);
  }
  if (options?.refresh) {
    params.set('refresh', '1');
  }
  const qs = params.toString();
  return requestJson<NexusQuotaResponse>(`/quota${qs ? `?${qs}` : ''}`, { method: 'GET' });
}
