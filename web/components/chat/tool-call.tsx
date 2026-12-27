import type { DynamicToolUIPart } from 'ai';

import {
  Check,
  ChevronRight,
  CircleAlert,
  CircleDashed,
  Search,
  Wrench,
} from 'lucide-react';
import { type ReactNode, useId, useState } from 'react';

import { MessageResponse } from '@/components/ai-elements/message';
import { ActivityPulse, Elapsed } from '@/components/chat/activity-line';
import { Reveal } from '@/components/ui/reveal';
import { formatDuration } from '@/lib/duration';
import { type TKey, type Translate } from '@/lib/i18n';
import {
  toolCallIcon,
  toolCallLabel,
  toolCallShortLabel,
} from '@/lib/search-status';
import {
  countLabel,
  tallyToolCalls,
  toolCallInputText,
  toolCallQuery,
  toolCallResultBadge,
  toolCallResultText,
  type ToolCallStatus,
  toolCallStatus,
} from '@/lib/tool-calls';
import { useT } from '@/lib/use-language';

const STATUS_ICONS: Record<ToolCallStatus, ReactNode> = {
  done: <Check className="size-3.5 text-primary" />,
  error: <CircleAlert className="size-3.5 text-destructive" />,
  incomplete: <CircleDashed className="size-3.5" />,
  running: <ActivityPulse />,
};

const STATUS_LABELS: Record<ToolCallStatus, TKey> = {
  done: 'toolCall.done',
  error: 'toolCall.failed',
  incomplete: 'toolCall.incomplete',
  running: 'toolCall.running',
};

// A call that did not finish says so in words; the rest rely on their icon.
const StatusText = ({ status }: { status: ToolCallStatus }) => {
  const t = useT();

  if (status === 'error') {
    return (
      <span className="shrink-0 text-xs text-destructive">
        {t(STATUS_LABELS.error)}
      </span>
    );
  }

  return status === 'incomplete' ? (
    <span className="shrink-0 text-xs text-muted-foreground/80">
      {t(STATUS_LABELS.incomplete)}
    </span>
  ) : (
    <span className="sr-only">{t(STATUS_LABELS[status])}</span>
  );
};

// Narrow screens get the compact name, so the query after it stays readable.
const ToolLabel = ({ tool }: { tool: string }) => {
  const t = useT();

  const label = toolCallLabel(t, tool);
  const shortLabel = toolCallShortLabel(t, tool);

  return shortLabel === null ? (
    label
  ) : (
    <>
      <span className="max-sm:hidden">{label}</span>
      <span className="sm:hidden">{shortLabel}</span>
    </>
  );
};

// A running call stands out; a finished one steps back to a quiet line.
const RUNNING_LOOK = {
  button: 'gap-2 rounded-lg px-3 py-1.5',
  icon: 'size-4 shrink-0',
  row: 'rounded-lg border border-primary/30 bg-primary/5 text-sm motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-top-1',
};
const FINISHED_LOOK = {
  button: 'gap-1.5 rounded-md py-0.5 pointer-coarse:py-2',
  icon: 'size-3.5 shrink-0',
  row: 'text-xs',
};

export const ToolCall = ({
  className = '',
  part,
  running = false,
}: {
  className?: string;
  part: DynamicToolUIPart;
  running?: boolean;
}) => {
  const t = useT();

  const [open, setOpen] = useState(false);
  const panelId = useId();
  const status = toolCallStatus(part, running);
  const ToolIcon = toolCallIcon(part.toolName);
  const query = toolCallInputText(part.input);
  const inlineQuery = toolCallQuery(part.input);
  const isRunning = status === 'running';
  const look = isRunning ? RUNNING_LOOK : FINISHED_LOOK;
  const result = toolCallResultText(t, part);
  const badge = toolCallResultBadge(t, part);

  return (
    <div
      className={`w-fit max-w-full ${look.row} ${className}`}
      data-state={status}
      data-testid="tool-call"
      data-tool={part.toolName}
    >
      <button
        aria-controls={open ? panelId : undefined}
        aria-expanded={open}
        className={`flex w-full min-w-0 items-center text-left text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${look.button}`}
        onClick={() => {
          setOpen(!open);
        }}
        type="button"
      >
        <ToolIcon
          aria-hidden="true"
          className={look.icon}
        />
        <span className="line-clamp-2 min-w-0 break-words">
          <span className={isRunning ? 'text-shimmer' : undefined}>
            <ToolLabel tool={part.toolName} />
          </span>
          {inlineQuery === null ? null : (
            <span className="text-foreground/80">{` „${inlineQuery}“`}</span>
          )}
        </span>
        <span
          aria-hidden="true"
          className="inline-flex size-4 shrink-0 items-center justify-center"
        >
          {STATUS_ICONS[status]}
        </span>
        <StatusText status={status} />
        {isRunning ? <Elapsed /> : null}
        {badge === null ? null : (
          <span
            className="shrink-0 text-xs tabular-nums text-muted-foreground/80 motion-safe:animate-in motion-safe:fade-in-0"
            data-testid="tool-call-count"
          >
            {badge}
          </span>
        )}
        <ChevronRight
          aria-hidden="true"
          className={`size-3 shrink-0 transition-transform ${open ? 'rotate-90' : ''}`}
        />
      </button>
      {open ? (
        <Reveal>
          <dl
            className="my-1 flex flex-col gap-1 border-l border-border/60 px-3 py-1 text-xs"
            data-testid="tool-call-panel"
            id={panelId}
          >
            {query === null ? null : (
              <div className="flex gap-2">
                <dt className="shrink-0 text-muted-foreground">
                  {t('toolCall.input')}
                </dt>
                <dd className="min-w-0 break-words">{query}</dd>
              </div>
            )}
            {result === null ? null : (
              <div className="flex gap-2">
                <dt className="shrink-0 text-muted-foreground">
                  {t('toolCall.result')}
                </dt>
                <dd
                  className={`min-w-0 break-words ${status === 'error' ? 'text-destructive' : ''}`}
                >
                  {result}
                </dd>
              </div>
            )}
          </dl>
        </Reveal>
      ) : null}
    </div>
  );
};

export type FinishedReasoning = {
  durationMs?: null | number;
  text: string;
};

const reasoningSummary = (
  t: Translate,
  { durationMs }: FinishedReasoning,
): string => {
  const label = t('thread.reasoning').toLocaleLowerCase('mk');

  return typeof durationMs === 'number' && durationMs > 0
    ? `${label} ${formatDuration(t, durationMs)}`
    : label;
};

// A finished run of calls collapses into one row that expands to the calls.
// Reasoning that led into the answer joins the same row, so the work behind an
// answer is one quiet line above it.
export const ToolCallGroup = ({
  className = '',
  parts,
  reasoning,
}: {
  className?: string;
  parts: readonly DynamicToolUIPart[];
  reasoning?: FinishedReasoning;
}) => {
  const t = useT();

  const [open, setOpen] = useState(false);
  const panelId = useId();
  const { problems, searches, tools } = tallyToolCalls(parts);
  const GroupIcon = searches > 0 ? Search : Wrench;
  const counts = [
    searches > 0
      ? countLabel(
          searches,
          t('toolCalls.searchOne'),
          t('toolCalls.searchMany'),
        )
      : null,
    tools > 0
      ? countLabel(tools, t('toolCalls.toolOne'), t('toolCalls.toolMany'))
      : null,
  ]
    .filter((label) => label !== null)
    .concat(reasoning === undefined ? [] : [reasoningSummary(t, reasoning)])
    .join(' · ');

  return (
    <div
      className={`flex flex-col gap-2 ${className}`}
      data-testid="tool-call-group"
    >
      <button
        aria-controls={open ? panelId : undefined}
        aria-expanded={open}
        className="flex w-fit max-w-full min-w-0 items-center gap-1.5 rounded-md py-0.5 text-left text-xs text-muted-foreground transition-colors pointer-coarse:py-2 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        data-testid="tool-call-summary"
        onClick={() => {
          setOpen(!open);
        }}
        type="button"
      >
        <GroupIcon
          aria-hidden="true"
          className="size-3.5 shrink-0"
        />
        <span className="min-w-0 break-words">{counts}</span>
        {problems > 0 ? (
          <span
            className="inline-flex shrink-0 items-center gap-1 text-xs tabular-nums text-destructive"
            data-testid="tool-call-problems"
          >
            <CircleAlert
              aria-hidden="true"
              className="size-3.5"
            />
            <span aria-hidden="true">{problems}</span>
            <span className="sr-only">
              {`${problems} ${t('toolCalls.problems')}`}
            </span>
          </span>
        ) : null}
        <ChevronRight
          aria-hidden="true"
          className={`size-3 shrink-0 transition-transform ${open ? 'rotate-90' : ''}`}
        />
      </button>
      {open ? (
        <Reveal>
          <div
            className="flex flex-col gap-2 border-l border-border/60 pl-3"
            id={panelId}
          >
            {reasoning === undefined ? null : (
              <div
                className="text-sm text-muted-foreground"
                data-testid="reasoning-panel"
              >
                <p className="mb-1 text-xs font-medium text-foreground/80">
                  {t('thread.reasoning')}
                </p>
                <MessageResponse>{reasoning.text}</MessageResponse>
              </div>
            )}
            {parts.map((part) => (
              <ToolCall
                key={part.toolCallId}
                part={part}
              />
            ))}
          </div>
        </Reveal>
      ) : null}
    </div>
  );
};
