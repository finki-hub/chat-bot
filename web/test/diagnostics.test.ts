import { describe, expect, it } from 'vitest';

import { toolTimes } from '@/lib/diagnostics';
import { translators } from '@/lib/i18n';

const t = translators.mk;

describe('toolTimes', () => {
  it('adds up calls with the same label and keeps first-use order', () => {
    expect(
      toolTimes(t, {
        tools: [
          { ms: 900, name: 'search_knowledge_base' },
          { ms: 120, name: 'get_course' },
          { ms: 600, name: 'search_knowledge_base' },
          { ms: 80, name: 'list_courses' },
        ],
      }),
    ).toStrictEqual([
      {
        count: 2,
        label: t('searchToolShort.search_knowledge_base'),
        ms: 1_500,
      },
      { count: 2, label: t('toolLabel.courses'), ms: 200 },
    ]);
  });

  it('is empty for answers stored before tool times were recorded', () => {
    expect(toolTimes(t, {})).toStrictEqual([]);
  });
});
