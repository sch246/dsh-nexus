import { PACKAGE_NAME } from './shared/types.js';
import { startNexusHost, type HostCordisContextLike } from './host/index.js';

export const name = PACKAGE_NAME;
export const inject = ['llm'] as const;

export * from './shared/types.js';
export * from './bridge/mcp-tool-bridge.js';
export * from './cli/cli-spawn.js';
export * from './cli/line-rpc.js';
export * from './providers/dsh-llm-types.js';
export * from './providers/prompt-serializer.js';
export * from './providers/stream-emitter.js';
export * from './providers/codex-driver.js';
export * from './providers/claude-driver.js';
export * from './providers/agy-driver.js';
export * from './providers/quota-service.js';
export * from './providers/cli-llm-adapter.js';
export * from './host/config-store.js';
export * from './host/http-api.js';
export * from './host/index.js';

export async function apply(ctx: HostCordisContextLike): Promise<void> {
  await startNexusHost(ctx);
}
