import type { MessageDiagnostics } from '@/lib/api-types';
import type { Translate } from '@/lib/i18n';

import { toolCallLabel, toolCallShortLabel } from '@/lib/search-status';

type ToolTime = { count: number; label: string; ms: number };

// One row per label in first-use order; several tools can share a label.
export const toolTimes = (
  t: Translate,
  { tools = [] }: MessageDiagnostics,
): readonly ToolTime[] => {
  const rows: ToolTime[] = [];

  for (const { ms, name } of tools) {
    const label = toolCallShortLabel(t, name) ?? toolCallLabel(t, name);
    const seen = rows.find((row) => row.label === label);

    if (seen === undefined) {
      rows.push({ count: 1, label, ms });
    } else {
      seen.count += 1;
      seen.ms += ms;
    }
  }

  return rows;
};
