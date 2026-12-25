import { beforeEach, describe, expect, it } from 'vitest';

import { DEFAULT_MODEL, useUiStore } from '@/lib/ui-store';

const STORAGE_KEY = 'finkiHub.ui';
const SONNET = 'claude-sonnet-5-6';
const LEGACY_MAPPINGS = [
  ['gpt-5.4', 'gpt-6.1-terra'],
  ['gpt-5.5', 'gpt-6.2-sol'],
  ['gemini-3.5-flash', 'gemini-helium'],
  [
    'openrouter:deepseek/deepseek-v4-flash',
    'openrouter:deepseek/deepseek-v4.1-flash-1214',
  ],
  [
    'openrouter:deepseek/deepseek-v4-flash-0731',
    'openrouter:deepseek/deepseek-v4.1-flash-1214',
  ],
  ['openrouter:qwen/qwen3.8-max', 'openrouter:qwen/qwen4-max'],
  ['gpt-5.6-luna', 'gpt-6-luna'],
  ['gpt-5.6-sol', 'gpt-6.2-sol'],
  ['claude-opus-4-8', 'claude-opus-5-6'],
  ['claude-sonnet-5', SONNET],
  ['claude-haiku-4-5', 'claude-haiku-5-5'],
  ['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite'],
  ['openrouter:x-ai/grok-4.6', 'openrouter:x-ai/grok-4.7'],
  ['openrouter:tencent/hy3', SONNET],
  ['claude-fable-5-1', 'claude-fable-5-2'],
  ['claude-opus-5-5', 'claude-opus-5-6'],
  ['claude-sonnet-5-5', SONNET],
  ['gemini-3.1-pro-preview', 'gemini-4-neon'],
  ['gemini-3.8-flash', 'gemini-helium'],
  ['gpt-5.4-nano', 'gpt-6-luna'],
  ['gpt-5.6-terra', 'gpt-6.1-terra'],
  ['gpt-6-astra', 'gpt-6.3-astra'],
  ['gpt-6.1-sol', 'gpt-6.2-sol'],
  ['opencode-go:glm-5.3', 'opencode-go:glm-5.4'],
  ['opencode-go:kimi-k3', 'opencode-go:kimi-k3.1-pro'],
  ['opencode-go:minimax-m3', 'opencode-go:minimax-m4'],
  ['opencode-go:qwen3.8-max', 'opencode-go:qwen4-max'],
  [
    'openrouter:deepseek/deepseek-v4.1-flash',
    'openrouter:deepseek/deepseek-v4.1-flash-1214',
  ],
  ['openrouter:minimax/minimax-m3', 'openrouter:minimax/minimax-m4'],
  ['openrouter:moonshotai/kimi-k3', 'openrouter:moonshotai/kimi-k3.1-pro'],
  ['openrouter:qwen/qwen3.8-27b', 'openrouter:qwen/qwen4-35b-a3b'],
  ['openrouter:qwen/qwen3.8-max-0902', 'openrouter:qwen/qwen4-max'],
  ['openrouter:z-ai/glm-5.3', 'openrouter:z-ai/glm-5.4'],
] as const;

const storeValue = (): { state: Record<string, unknown>; version: number } =>
  JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}') as {
    state: Record<string, unknown>;
    version: number;
  };

describe('versioned persisted model selection', () => {
  beforeEach(() => {
    localStorage.clear();
    useUiStore.setState({
      activeConversationId: null,
      model: DEFAULT_MODEL,
      reasoning: false,
      webSearch: false,
    });
  });

  it('keeps exactly the known migration entries', () => {
    expect(LEGACY_MAPPINGS).toHaveLength(33);
  });

  it.each(LEGACY_MAPPINGS)(
    'migrates version 0 %s to %s once and persists version 2',
    async (legacyModel, currentModel) => {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          state: {
            activeConversationId: 'saved-conversation',
            model: legacyModel,
            reasoning: true,
          },
          version: 0,
        }),
      );

      await useUiStore.persist.rehydrate();

      expect(useUiStore.getState()).toMatchObject({
        activeConversationId: 'saved-conversation',
        model: currentModel,
        reasoning: true,
      });
      expect(storeValue()).toStrictEqual({
        state: {
          activeConversationId: 'saved-conversation',
          model: currentModel,
          reasoning: true,
          resumableConversationId: null,
          webSearch: false,
        },
        version: 2,
      });
    },
  );

  it('moves a version 1 selection to its replacement', async () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ state: { model: 'claude-sonnet-5-5' }, version: 1 }),
    );

    await useUiStore.persist.rehydrate();

    expect(useUiStore.getState().model).toBe(SONNET);
    expect(storeValue().version).toBe(2);
  });

  it('preserves unknown model preferences during version 0 migration', async () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ state: { model: 'unknown-model-id' }, version: 0 }),
    );

    await useUiStore.persist.rehydrate();

    expect(useUiStore.getState().model).toBe('unknown-model-id');
    expect(storeValue()).toMatchObject({
      state: { model: 'unknown-model-id' },
      version: 2,
    });
  });

  it('defaults to the sponsored model', () => {
    expect(DEFAULT_MODEL).toBe('gpt-6-luna');
  });

  it('keeps a persisted keyed model selection over the default', async () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ state: { model: SONNET }, version: 2 }),
    );

    await useUiStore.persist.rehydrate();

    expect(useUiStore.getState().model).toBe(SONNET);
  });

  it('does not rerun migration for version 2 persisted data', async () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ state: { model: 'claude-sonnet-5' }, version: 2 }),
    );

    await useUiStore.persist.rehydrate();

    expect(useUiStore.getState().model).toBe('claude-sonnet-5');
    expect(storeValue()).toStrictEqual({
      state: { model: 'claude-sonnet-5' },
      version: 2,
    });
  });

  it('ignores malformed persisted fields and preserves the safe current defaults', async () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        state: {
          activeConversationId: [],
          model: { id: 'gpt-5.6-luna' },
          reasoning: 'yes',
        },
        version: 0,
      }),
    );

    await useUiStore.persist.rehydrate();

    expect(useUiStore.getState()).toMatchObject({
      activeConversationId: null,
      model: DEFAULT_MODEL,
      reasoning: false,
    });
  });

  it('starts with web search off and remembers turning it on', () => {
    expect(useUiStore.getState().webSearch).toBe(false);

    useUiStore.getState().setWebSearch(true);

    expect(storeValue().state['webSearch']).toBe(true);
  });

  it('keeps model selections verbatim outside the one-time migration', () => {
    useUiStore.getState().setModel('gpt-5.6-sol');

    expect(useUiStore.getState().model).toBe('gpt-5.6-sol');
    expect(storeValue()).toMatchObject({
      state: { model: 'gpt-5.6-sol' },
      version: 2,
    });
  });
});
