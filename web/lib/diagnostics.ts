import type { MessageDiagnostics } from '@/lib/api-types';

type ToolTime = { count: number; ms: number; name: string };

// One row per tool in first-use order; repeated calls add up.
export const toolTimes = ({
  tools = [],
}: MessageDiagnostics): readonly ToolTime[] => {
  const rows: ToolTime[] = [];

  for (const { ms, name } of tools) {
    const seen = rows.find((row) => row.name === name);

    if (seen === undefined) {
      rows.push({ count: 1, ms, name });
    } else {
      seen.count += 1;
      seen.ms += ms;
    }
  }

  return rows;
};
