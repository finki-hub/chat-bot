import { describe, expect, it } from 'vitest';

import { toolTimes } from '@/lib/diagnostics';

describe('toolTimes', () => {
  it('adds up repeated calls and keeps first-use order', () => {
    expect(
      toolTimes({
        tools: [
          { ms: 900, name: 'search_knowledge_base' },
          { ms: 120, name: 'get_course' },
          { ms: 600, name: 'search_knowledge_base' },
        ],
      }),
    ).toStrictEqual([
      { count: 2, ms: 1_500, name: 'search_knowledge_base' },
      { count: 1, ms: 120, name: 'get_course' },
    ]);
  });

  it('is empty for answers stored before tool times were recorded', () => {
    expect(toolTimes({})).toStrictEqual([]);
  });
});
