import { describe, expect, it } from 'vitest';

import {
  isReasoningCapableModel,
  isReasoningEnabledForModel,
  isReasoningMandatoryModel,
} from '@/lib/reasoning';

describe('isReasoningCapableModel', () => {
  it('is true for reasoning-capable model families', () => {
    const capable = [
      'claude-sonnet-5-6',
      'claude-fable-5-2',
      'claude-opus-5-6',
      'gemini-helium',
      'claude-haiku-5-5',
      'gpt-5.4-mini',
      'gpt-6.2-sol',
      'gpt-6-luna',
      'gpt-6.3-astra',
      'openrouter:deepseek/deepseek-v4.1-flash-1214',
      'openrouter:deepseek/deepseek-v4-pro-0813',
      'openrouter:moonshotai/kimi-k3.1-pro',
      'openrouter:qwen/qwen4-max',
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
      'qwen3:14b-q4_K_M',
    ];

    expect(capable.map(isReasoningCapableModel)).toStrictEqual(
      capable.map(() => true),
    );
  });

  it('is false for non-reasoning models', () => {
    const incapable = [
      'qwen3:30b-a3b-instruct-2507-q4_K_M',
      'gpt-7-unknown',
      'opencode-go:unvalidated-model',
      'opencode-go:gpt-6-luna-custom',
      'BAAI/bge-m3',
    ];

    expect(incapable.map(isReasoningCapableModel)).toStrictEqual(
      incapable.map(() => false),
    );
  });
});

describe('mandatory reasoning policy', () => {
  const mandatoryModels = [
    'claude-opus-5-6',
    'openrouter:z-ai/glm-5.4',
    'openrouter:minimax/minimax-m4',
    'openrouter:x-ai/grok-4.7',
    'opencode-go:grok-4.7',
    'opencode-go:glm-5.4',
    'opencode-go:kimi-k3.1-pro',
    'opencode-go:minimax-m4',
  ];

  it('identifies only models whose provider cannot disable reasoning', () => {
    expect(mandatoryModels.map(isReasoningMandatoryModel)).toStrictEqual(
      mandatoryModels.map(() => true),
    );
    expect(
      isReasoningMandatoryModel('openrouter:deepseek/deepseek-v4-pro-0813'),
    ).toBe(false);
    expect(isReasoningMandatoryModel('claude-sonnet-5-6')).toBe(false);
    expect(isReasoningMandatoryModel('openrouter:qwen/qwen4-max')).toBe(false);
  });

  it('keeps adaptive Fable reasoning enabled', () => {
    expect(isReasoningMandatoryModel('claude-fable-5-2')).toBe(true);
    expect(isReasoningEnabledForModel('claude-fable-5-2', false)).toBe(true);
  });

  it('keeps mandatory reasoning enabled when the stored preference is false', () => {
    expect(
      mandatoryModels.map((model) => isReasoningEnabledForModel(model, false)),
    ).toStrictEqual(mandatoryModels.map(() => true));
    expect(
      isReasoningEnabledForModel(
        'openrouter:deepseek/deepseek-v4-pro-0813',
        false,
      ),
    ).toBe(false);
  });
});
