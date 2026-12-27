import { describe, expect, it } from 'vitest';

import { formatSpanLabel, translators } from '@/lib/i18n';
import { mk as messages } from '@/lib/locales/mk';

const t = translators.mk;

describe('i18n', () => {
  it('returns the Macedonian string for a known key', () => {
    expect(t('sidebar.new')).toBe('Нов разговор');
    expect(t('thread.emptyTitle')).toBe('Започни разговор');
    expect(t('error.retry')).toBe('Обиди се повторно');
    expect(t('error.interrupted')).toBe(
      'Одговорот е прекинат поради грешка и можеби е нецелосен.',
    );
  });

  it('exposes the flat dictionary', () => {
    expect(messages['actions.copy']).toBe('Копирај');
    expect(messages['app.title']).toBe('ФИНКИ Хаб');
  });

  it('keeps narrow-dialog semantic phrases nonbreaking', () => {
    expect(t('settings.credentialsDescription')).toContain(
      'Тие\u{00A0}се\u{00A0}користат',
    );
    expect(t('settings.credentialsDescription')).toContain('LLM\u{00A0}чекори');
    expect(t('settings.credentialsDescription')).toContain(
      'за\u{00A0}твоите\u{00A0}разговори',
    );
    expect(t('settings.baseUrlHint')).toContain(
      'за\u{00A0}стандардниот\u{00A0}endpoint',
    );
    expect(t('settings.credentialBaseUrlError')).toContain(
      'Остави\u{00A0}го\u{00A0}полето\u{00A0}празно',
    );
    expect(t('settings.credentialBaseUrlError')).toContain(
      'или\u{00A0}побарај',
    );
  });

  it('covers every documented key with non-empty values', () => {
    const keys = Object.keys(messages);

    expect(keys.length).toBeGreaterThanOrEqual(20);

    for (const key of keys) {
      expect(messages[key as keyof typeof messages].length).toBeGreaterThan(0);
    }
  });

  it('translates every diagnostics span emitted by the API', () => {
    const labels = {
      'agent.mcp_tools': 'агент: алатки',
      'agent.setup': 'агент: подготовка',
      links: 'врски',
      'links.rerank': 'рерангирање врски',
      'retrieval.contextualize': 'контекстуализација',
      'retrieval.embed': 'вградување',
      'retrieval.expand': 'проширување',
      'retrieval.hyde': 'хипотетички документ (HyDE)',
      'retrieval.query_rewrite': 'преформулација на прашање',
      'retrieval.query_transform': 'трансформација на прашање',
      'retrieval.rerank': 'рерангирање',
      'retrieval.vector_search': 'векторско пребарување',
    } as const;

    for (const [key, label] of Object.entries(labels)) {
      expect(formatSpanLabel(t, key)).toBe(label);
    }
  });

  it('falls back to the raw key for an unknown diagnostics span', () => {
    expect(formatSpanLabel(t, 'retrieval.future_stage')).toBe(
      'retrieval.future_stage',
    );
  });
});
