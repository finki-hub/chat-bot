import { describe, expect, it } from 'vitest';

import type { ModelDescriptor } from '@/lib/api-types';

/* eslint-disable camelcase -- fixtures mirror the Python catalog wire contract. */
import { translators } from '@/lib/i18n';
import {
  CURATED_MODEL_DESCRIPTORS,
  groupModelsByProvider,
  isModelAvailable,
  isSponsoredModel,
  parseModelCatalog,
  providerLabel,
  recoverSelectedModel,
} from '@/lib/model-catalog';

const t = translators.mk;

const OPENAI = 'openai';
const GOOGLE = 'google';
const ANTHROPIC = 'anthropic';
const OLLAMA = 'ollama';
const OPENROUTER = 'openrouter';
const LIVE = 'live';
const GPT = 'gpt-6.3-astra';
const LUNA = 'gpt-6-luna';
const RETIRED_GPT = 'gpt-5.4';
const RETIRED_GPT_5_5 = 'gpt-5.5';
const RETIRED_DEEPSEEK_FLASH = 'openrouter:deepseek/deepseek-v4-flash';
const RETIRED_DEEPSEEK_FLASH_DATED =
  'openrouter:deepseek/deepseek-v4-flash-0731';
const RETIRED_QWEN_MAX_ALIAS = 'openrouter:qwen/qwen3.8-max';
const QWEN_MAX = 'openrouter:qwen/qwen4-max';
const GPT_TERRA = 'gpt-6.1-terra';
const GPT_MINI = 'gpt-5.4-mini';
const GPT_MINI_NAME = 'GPT-5.4 Mini';
const GEMINI_PRO = 'gemini-4-neon';
const CLAUDE_OPUS = 'claude-opus-5-6';
const CLAUDE_LEGACY = 'claude-sonnet-4-6';
const QWEN_THINKING = 'qwen3:30b-a3b-thinking-2507-q4_K_M';

const EXPECTED_CURATED_IDS = [
  'gpt-6.3-astra',
  'gpt-6.2-sol',
  'gpt-6.1-terra',
  LUNA,
  GPT_MINI,
  'gemini-helium',
  'gemini-4-neon',
  'gemini-3.5-flash-lite',
  'claude-fable-5-2',
  'claude-opus-5-6',
  'claude-sonnet-5-6',
  'claude-haiku-5-5',
  'openrouter:deepseek/deepseek-v4.1-flash-1214',
  'openrouter:deepseek/deepseek-v4-pro-0813',
  'openrouter:z-ai/glm-5.4',
  'openrouter:moonshotai/kimi-k3.1-pro',
  QWEN_MAX,
  'openrouter:qwen/qwen4-35b-a3b',
  'openrouter:minimax/minimax-m4',
  'openrouter:x-ai/grok-4.7',
  'opencode-go:gpt-6-luna',
  'opencode-go:grok-4.7',
  'opencode-go:claude-haiku-5-5',
  'opencode-go:minimax-m4',
  'opencode-go:qwen4-max',
  'opencode-go:glm-5.4',
  'opencode-go:kimi-k3.1-pro',
  'opencode-go:deepseek-v4.1-flash',
  'opencode-go:deepseek-v4-pro',
  'qwen3:30b-a3b-thinking-2507-q4_K_M',
  'qwen3:30b-a3b-instruct-2507-q4_K_M',
  'qwen3:14b-q4_K_M',
];

const descriptor = (id: string, provider: string): ModelDescriptor => ({
  id,
  name: id,
  provider,
});

const typedModels = [
  {
    capabilities: { reasoning: true },
    description: 'OpenAI flagship reasoning model.',
    id: GPT,
    name: 'GPT-6.3 Astra',
    pricing: { input: 2.5, output: 15 },
    provider: OPENAI,
  },
  { id: GPT_MINI, name: GPT_MINI_NAME, provider: OPENAI },
  {
    id: GEMINI_PRO,
    name: 'Gemini 4 Neon',
    provider: GOOGLE,
  },
  {
    id: CLAUDE_OPUS,
    name: 'Claude Opus 5.6',
    provider: ANTHROPIC,
  },
  {
    id: QWEN_THINKING,
    loaded: true,
    name: 'Qwen3 30B Thinking',
    provider: OLLAMA,
  },
];

const typedCatalog = (source: string = LIVE) => ({
  models: typedModels,
  source,
  version: 1,
});

describe('parseModelCatalog', () => {
  it('exposes the complete executable fallback catalog', () => {
    expect(Object.keys(CURATED_MODEL_DESCRIPTORS)).toStrictEqual(
      EXPECTED_CURATED_IDS,
    );
    expect(Object.keys(CURATED_MODEL_DESCRIPTORS)).toHaveLength(32);
    expect(Object.keys(CURATED_MODEL_DESCRIPTORS).slice(-3)).toStrictEqual([
      'qwen3:30b-a3b-thinking-2507-q4_K_M',
      'qwen3:30b-a3b-instruct-2507-q4_K_M',
      'qwen3:14b-q4_K_M',
    ]);
  });

  it('parses a typed catalog and keeps only the web-relevant fields', () => {
    const catalog = parseModelCatalog(typedCatalog());

    expect(catalog.source).toBe(LIVE);
    expect(catalog.version).toBe(1);
    expect(catalog.models).toHaveLength(5);
    expect(catalog.models[0]).toStrictEqual({
      description: 'OpenAI flagship reasoning model.',
      id: GPT,
      name: 'GPT-6.3 Astra',
      provider: OPENAI,
    });
    expect(catalog.models.at(-1)).toMatchObject({
      id: QWEN_THINKING,
      loaded: true,
      provider: OLLAMA,
    });
  });

  it('preserves approved sponsored access metadata and strips secret fields', () => {
    const catalog = parseModelCatalog({
      models: [
        {
          api_key: 'do-not-forward',
          availability: 'sponsored',
          base_url: 'https://sponsor.invalid',
          endpoint: 'https://sponsor.invalid/v1',
          id: LUNA,
          name: 'GPT-6 Luna',
          provider: OPENAI,
          sponsored_quota: {
            limit: 10,
            remaining: 7,
            resets_at: '2026-07-18T12:00:00Z',
          },
        },
      ],
      source: LIVE,
      version: 1,
    });

    expect(catalog.models).toStrictEqual([
      {
        availability: 'sponsored',
        id: 'gpt-6-luna',
        name: 'GPT-6 Luna',
        provider: OPENAI,
        sponsored_quota: {
          limit: 10,
          remaining: 7,
          resets_at: '2026-07-18T12:00:00Z',
        },
      },
    ]);
  });

  it('drops malformed sponsored metadata without inferring sponsored access', () => {
    const catalog = parseModelCatalog({
      models: [
        {
          availability: 'sponsored-by-secret',
          id: GPT_MINI,
          name: GPT_MINI_NAME,
          provider: OPENAI,
          sponsored_quota: {
            limit: 2,
            remaining: 3,
            resets_at: 'not-a-reset',
          },
        },
      ],
      source: LIVE,
      version: 1,
    });

    expect(catalog.models).toStrictEqual([
      { id: GPT_MINI, name: GPT_MINI_NAME, provider: OPENAI },
    ]);
  });

  it('preserves an unknown Ollama loaded status', () => {
    const catalog = parseModelCatalog({
      models: [
        {
          id: 'llama3.2:latest',
          loaded: null,
          name: 'llama3.2:latest',
          provider: OLLAMA,
        },
      ],
      source: LIVE,
      version: 1,
    });

    expect(catalog.models[0]).toMatchObject({ loaded: null });
  });

  it('normalizes every curated legacy id with its immutable fallback descriptor', () => {
    const catalog = parseModelCatalog(EXPECTED_CURATED_IDS);

    expect(catalog.source).toBe(LIVE);
    expect(catalog.models).toStrictEqual(
      Object.values(CURATED_MODEL_DESCRIPTORS),
    );
  });

  it('preserves the curated display name for a legacy string-array entry', () => {
    expect(parseModelCatalog([QWEN_MAX]).models).toStrictEqual([
      {
        id: QWEN_MAX,
        name: 'Qwen4 Max',
        provider: OPENROUTER,
      },
    ]);
  });

  it('uses inferred provider and raw id name for an unknown legacy id', () => {
    const unknown = 'acme/new-model';

    expect(parseModelCatalog([unknown]).models).toStrictEqual([
      descriptor(unknown, 'acme'),
    ]);
  });

  it('keeps OpenCode Go wire IDs grouped as OpenCode Go, not Ollama', () => {
    expect(
      parseModelCatalog(['opencode-go:deepseek-v4.1-flash']).models,
    ).toStrictEqual([
      {
        id: 'opencode-go:deepseek-v4.1-flash',
        name: 'DeepSeek V4.1 Flash',
        provider: 'opencode-go',
      },
    ]);
    expect(providerLabel(t, 'opencode-go')).toBe('OpenCode Go');
  });

  it('preserves all backend-provided ids from mixed legacy catalogs', () => {
    const catalog = parseModelCatalog([
      RETIRED_GPT,
      'ollama:runtime-model',
      GPT_MINI,
      'gemini-3.5-flash',
      RETIRED_DEEPSEEK_FLASH_DATED,
      RETIRED_QWEN_MAX_ALIAS,
      QWEN_MAX,
    ]);

    expect(catalog.models.map((model) => model.id)).toStrictEqual([
      RETIRED_GPT,
      'ollama:runtime-model',
      GPT_MINI,
      'gemini-3.5-flash',
      RETIRED_DEEPSEEK_FLASH_DATED,
      RETIRED_QWEN_MAX_ALIAS,
      QWEN_MAX,
    ]);
  });

  it('preserves backend-provided ids from typed catalogs', () => {
    const catalog = parseModelCatalog({
      models: [
        { id: RETIRED_GPT_5_5, name: 'GPT-5.5', provider: OPENAI },
        {
          id: 'llama3.3:runtime',
          name: 'llama3.3:runtime',
          provider: OLLAMA,
        },
        {
          id: 'gpt-5.4-mini',
          name: GPT_MINI_NAME,
          provider: OPENAI,
        },
        {
          id: RETIRED_DEEPSEEK_FLASH,
          name: 'DeepSeek V4 Flash',
          provider: OPENROUTER,
        },
        {
          id: RETIRED_QWEN_MAX_ALIAS,
          name: 'Qwen4 Max',
          provider: OPENROUTER,
        },
        {
          id: QWEN_MAX,
          name: 'Qwen4 Max',
          provider: OPENROUTER,
        },
      ],
      source: LIVE,
      version: 1,
    });

    expect(catalog.models.map((model) => model.id)).toStrictEqual([
      RETIRED_GPT_5_5,
      'llama3.3:runtime',
      'gpt-5.4-mini',
      RETIRED_DEEPSEEK_FLASH,
      RETIRED_QWEN_MAX_ALIAS,
      QWEN_MAX,
    ]);
  });

  it.each([
    { models: typedModels, source: LIVE, version: 2 },
    { models: typedModels, source: 'weird', version: 1 },
    {
      models: [{ id: GPT_MINI, name: GPT_MINI_NAME }],
      source: LIVE,
      version: 1,
    },
  ])('rejects a malformed typed catalog envelope', (payload) => {
    expect(parseModelCatalog(payload)).toStrictEqual({
      models: [],
      source: 'error',
      version: 1,
    });
  });

  it('rejects a typed entry with no usable name', () => {
    const catalog = parseModelCatalog({
      models: [{ id: 'mystery-model', provider: OPENAI }],
      source: 'snapshot',
      version: 1,
    });

    expect(catalog).toStrictEqual({ models: [], source: 'error', version: 1 });
  });

  it('rejects the envelope when an entry has no string id', () => {
    const catalog = parseModelCatalog({
      models: [
        { name: 'No id', provider: OPENAI },
        { id: GPT_MINI, name: GPT_MINI_NAME, provider: OPENAI },
      ],
      source: LIVE,
      version: 1,
    });

    expect(catalog).toStrictEqual({ models: [], source: 'error', version: 1 });
  });

  it('keeps a stale source reported by the BFF', () => {
    const catalog = parseModelCatalog(typedCatalog('stale'));

    expect(catalog.source).toBe('stale');
  });

  it('returns an empty error catalog for non-catalog junk', () => {
    const junkValues: unknown[] = [
      { models: 'oops' },
      null,
      42,
      'nope',
      undefined,
    ];

    for (const junk of junkValues) {
      const catalog = parseModelCatalog(junk);

      expect(catalog).toStrictEqual({
        models: [],
        source: 'error',
        version: 1,
      });
    }
  });

  it('treats an empty legacy list as a valid empty catalog', () => {
    expect(parseModelCatalog([])).toStrictEqual({
      models: [],
      source: LIVE,
      version: 1,
    });
  });

  it('treats an empty typed catalog as an error', () => {
    expect(
      parseModelCatalog({ models: [], source: LIVE, version: 1 }),
    ).toStrictEqual({
      models: [],
      source: 'error',
      version: 1,
    });
  });
});

describe('groupModelsByProvider', () => {
  it('groups by first-seen provider while preserving API order within providers', () => {
    const { models } = parseModelCatalog(typedCatalog());

    const groups = groupModelsByProvider(models);

    expect(groups.map(({ provider }) => provider)).toStrictEqual([
      OPENAI,
      GOOGLE,
      ANTHROPIC,
      OLLAMA,
    ]);
    expect(groups[0]?.models.map((model) => model.id)).toStrictEqual([
      GPT,
      GPT_MINI,
    ]);
  });

  it('is stable for models that share a provider', () => {
    const { models } = parseModelCatalog([GPT_TERRA, GPT_MINI]);

    const groups = groupModelsByProvider(models);

    expect(groups).toHaveLength(1);
    expect(groups[0]?.models.map((model) => model.id)).toStrictEqual([
      GPT_TERRA,
      GPT_MINI,
    ]);
  });
});

describe('model access predicates', () => {
  const openAiCredentials = new Set([OPENAI]);
  const noCredentials = new Set<string>();

  it('uses provider credentials for legacy descriptors with no availability', () => {
    const legacy = descriptor(GPT_MINI, OPENAI);

    expect(isModelAvailable(legacy, openAiCredentials)).toBe(true);
    expect(isModelAvailable(legacy, noCredentials)).toBe(false);
    expect(isSponsoredModel(legacy)).toBe(false);
  });

  it('requires an OpenCode Go key for curated models and never treats them as sponsored', () => {
    const model = descriptor('opencode-go:gpt-6-luna', 'opencode-go');

    expect(isModelAvailable(model, noCredentials)).toBe(false);

    expect(isModelAvailable(model, new Set(['opencode-go']))).toBe(true);
    expect(isSponsoredModel(model)).toBe(false);
  });

  it.each(['sponsored', 'both'] as const)(
    'allows %s models without provider credentials',
    (availability) => {
      const model = { ...descriptor(LUNA, OPENAI), availability };

      expect(isModelAvailable(model, noCredentials)).toBe(true);
      expect(isSponsoredModel(model)).toBe(true);
    },
  );

  it('requires BYOK credentials and blocks explicitly unavailable models', () => {
    expect(
      isModelAvailable(
        { ...descriptor(GPT_MINI, OPENAI), availability: 'byok' },
        noCredentials,
      ),
    ).toBe(false);
    expect(
      isModelAvailable(
        { ...descriptor(GPT_MINI, OPENAI), availability: 'byok' },
        openAiCredentials,
      ),
    ).toBe(true);
    expect(
      isModelAvailable(
        { ...descriptor(LUNA, OPENAI), availability: 'unavailable' },
        openAiCredentials,
      ),
    ).toBe(false);
  });
});

describe('recoverSelectedModel', () => {
  const { models } = parseModelCatalog(typedCatalog());

  it('keeps the current model when it is still in the catalog', () => {
    expect(recoverSelectedModel(models, GEMINI_PRO, GPT)).toBe(GEMINI_PRO);
  });

  it('falls back to the default when the current model is gone', () => {
    expect(recoverSelectedModel(models, CLAUDE_LEGACY, GPT_MINI)).toBe(
      GPT_MINI,
    );
  });

  it('falls back to the first model when neither current nor default exist', () => {
    expect(recoverSelectedModel(models, 'ghost', 'also-ghost')).toBe(GPT);
  });

  it('does not translate retired ids outside the persisted-state migration', () => {
    const replacementAndDefault = [
      descriptor('gpt-6-luna', OPENAI),
      descriptor(GPT_MINI, OPENAI),
    ];

    expect(
      recoverSelectedModel(replacementAndDefault, 'gpt-5.6-luna', GPT_MINI),
    ).toBe(GPT_MINI);
  });

  it('keeps the current model when the catalog is empty', () => {
    expect(recoverSelectedModel([], CLAUDE_LEGACY, GPT)).toBe(CLAUDE_LEGACY);
  });

  it('recovers an unsupported selection to the current visible default', () => {
    const { models: curatedModels } = parseModelCatalog(EXPECTED_CURATED_IDS);

    expect(
      recoverSelectedModel(curatedModels, 'unknown-selection', GPT_MINI),
    ).toBe(GPT_MINI);
  });
});

describe('providerLabel', () => {
  it('maps known providers to their display label', () => {
    expect(providerLabel(t, OPENAI)).toBe('OpenAI');
    expect(providerLabel(t, ANTHROPIC)).toBe('Anthropic');
    expect(providerLabel(t, OPENROUTER)).toBe('OpenRouter');
  });

  it('returns the raw provider for unknown buckets', () => {
    expect(providerLabel(t, 'BAAI')).toBe('BAAI');
  });
});

/* eslint-enable camelcase -- end wire-contract fixtures. */
