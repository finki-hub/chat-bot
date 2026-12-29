'use client';

import { ChevronRight, Ellipsis } from 'lucide-react';
import { type ReactNode, useId, useState } from 'react';

import type { MyUIMessage, RetrievedSource } from '@/lib/api-types';

import { SourcesPanel, SourcesToggle } from '@/components/chat/source-cards';
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from '@/components/ui/popover';
import { analytics } from '@/lib/analytics';
import { useCitations } from '@/lib/citation-context';
import { toolTimes } from '@/lib/diagnostics';
import { formatDuration } from '@/lib/duration';
import { formatSpanLabel, type Translate } from '@/lib/i18n';
import { sourceGroupCount } from '@/lib/source-groups';
import { useT } from '@/lib/use-language';

type Diagnostics = NonNullable<MyUIMessage['metadata']>['diagnostics'];
type Timing = NonNullable<MyUIMessage['metadata']>['timing'];

const formatMs = (t: Translate, ms: null | number | undefined): string =>
  typeof ms === 'number' ? formatDuration(t, ms) : '—';

const DiagnosticsRow = ({
  label,
  value,
  valueClassName = 'shrink-0 tabular-nums',
}: {
  label: string;
  value: string;
  valueClassName?: string;
}) => (
  <div className="flex items-center justify-between gap-6">
    <span className="min-w-0 truncate text-muted-foreground">{label}</span>
    <span className={valueClassName}>{value}</span>
  </div>
);

const DiagnosticsGroup = ({ children }: { children: ReactNode }) => (
  <div className="flex flex-col gap-1 border-t border-border/60 pt-2 first:border-t-0 first:pt-0">
    {children}
  </div>
);

const CostDiagnosticsRow = ({
  cost,
}: {
  cost: NonNullable<Diagnostics>['cost'];
}) => {
  const t = useT();

  return cost === undefined ? null : (
    <DiagnosticsRow
      label={t('diagnostics.cost')}
      value={`$${cost.totalUsd.toFixed(6)}`}
    />
  );
};

const ServerTiming = ({
  diagnostics,
}: {
  diagnostics: NonNullable<Diagnostics>;
}) => {
  const t = useT();

  return Object.keys(diagnostics).length === 0 ? null : (
    <DiagnosticsGroup>
      {typeof diagnostics.thinkingMs === 'number' ? (
        <DiagnosticsRow
          label={t('diagnostics.thinking')}
          value={formatMs(t, diagnostics.thinkingMs)}
        />
      ) : null}
      <DiagnosticsRow
        label={t('diagnostics.serverTotal')}
        value={formatMs(t, diagnostics.serverTotalMs)}
      />
      <DiagnosticsRow
        label={t('diagnostics.serverFirstByte')}
        value={formatMs(t, diagnostics.serverTtftMs)}
      />
      {typeof diagnostics.serverFirstTextMs === 'number' ? (
        <DiagnosticsRow
          label={t('diagnostics.serverFirstText')}
          value={formatMs(t, diagnostics.serverFirstTextMs)}
        />
      ) : null}
      {typeof diagnostics.modelMs === 'number' ? (
        <DiagnosticsRow
          label={t('diagnostics.modelTime')}
          value={formatMs(t, diagnostics.modelMs)}
        />
      ) : null}
      {typeof diagnostics.modelTurns === 'number' &&
      diagnostics.modelTurns > 0 ? (
        <DiagnosticsRow
          label={t('diagnostics.modelTurns')}
          value={String(diagnostics.modelTurns)}
        />
      ) : null}
    </DiagnosticsGroup>
  );
};

const ToolTimes = ({
  diagnostics,
}: {
  diagnostics: NonNullable<Diagnostics>;
}) => {
  const t = useT();

  const tools = toolTimes(t, diagnostics);

  return tools.length === 0 ? null : (
    <DiagnosticsGroup>
      <p className="text-muted-foreground/70">{t('diagnostics.tools')}</p>
      {tools.map(({ count, label, ms }) => (
        <DiagnosticsRow
          key={label}
          label={count > 1 ? `${label} ×${count}` : label}
          value={formatMs(t, ms)}
        />
      ))}
    </DiagnosticsGroup>
  );
};

const isPositive = (value: number | undefined): value is number =>
  value !== undefined && value > 0;

const TokenUsage = ({
  diagnostics,
}: {
  diagnostics: NonNullable<Diagnostics>;
}) => {
  const t = useT();

  const { tokens, tokensPerSecond } = diagnostics;

  return tokens === undefined ? null : (
    <DiagnosticsGroup>
      <DiagnosticsRow
        label={t('diagnostics.tokensTotal')}
        value={String(tokens.total)}
      />
      <DiagnosticsRow
        label={t('diagnostics.tokensInput')}
        value={String(tokens.input)}
      />
      {isPositive(tokens.cached) ? (
        <DiagnosticsRow
          label={t('diagnostics.tokensCached')}
          value={String(tokens.cached)}
        />
      ) : null}
      <DiagnosticsRow
        label={t('diagnostics.tokensOutput')}
        value={String(tokens.output)}
      />
      {isPositive(tokens.reasoning) ? (
        <DiagnosticsRow
          label={t('diagnostics.tokensReasoning')}
          value={String(tokens.reasoning)}
        />
      ) : null}
      {typeof tokensPerSecond === 'number' ? (
        <DiagnosticsRow
          label={t('diagnostics.throughput')}
          value={String(Math.round(tokensPerSecond))}
        />
      ) : null}
      <CostDiagnosticsRow cost={diagnostics.cost} />
    </DiagnosticsGroup>
  );
};

const NO_DIAGNOSTICS: NonNullable<Diagnostics> = {};

const DiagnosticsCard = ({
  diagnostics,
  inferenceModel,
  timing,
  traceId,
}: {
  diagnostics: NonNullable<Diagnostics>;
  inferenceModel?: string;
  timing: NonNullable<Timing>;
  traceId?: string;
}) => {
  const t = useT();

  const spans = Object.entries(diagnostics.spans ?? {});
  const hasRetrievalShape =
    typeof diagnostics.candidateCount === 'number' ||
    typeof diagnostics.topDistance === 'number';

  return (
    <div className="flex flex-col gap-2 text-xs">
      <p className="font-medium text-foreground">{t('diagnostics.title')}</p>
      <DiagnosticsGroup>
        <DiagnosticsRow
          label={t('diagnostics.total')}
          value={formatMs(t, timing.totalMs)}
        />
        {inferenceModel ? (
          <DiagnosticsRow
            label={t('diagnostics.model')}
            value={inferenceModel}
          />
        ) : null}
      </DiagnosticsGroup>
      <details className="group/technical">
        <summary className="flex cursor-pointer list-none items-center gap-1 rounded-md py-1 text-muted-foreground transition-colors pointer-coarse:py-2.5 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring [&::-webkit-details-marker]:hidden">
          <ChevronRight
            aria-hidden="true"
            className="size-3 transition-transform group-open/technical:rotate-90"
          />
          {t('diagnostics.technical')}
        </summary>
        <div className="flex flex-col gap-2 pt-2">
          {!traceId && timing.ttftMs === null ? null : (
            <DiagnosticsGroup>
              {timing.ttftMs === null ? null : (
                <DiagnosticsRow
                  label={t('diagnostics.firstToken')}
                  value={formatMs(t, timing.ttftMs)}
                />
              )}
              {traceId ? (
                <DiagnosticsRow
                  label={t('diagnostics.traceId')}
                  value={traceId}
                  valueClassName="max-w-44 break-all text-right font-mono text-[0.6875rem] leading-snug"
                />
              ) : null}
            </DiagnosticsGroup>
          )}
          <ServerTiming diagnostics={diagnostics} />
          <ToolTimes diagnostics={diagnostics} />
          {spans.length === 0 ? null : (
            <DiagnosticsGroup>
              <p className="text-muted-foreground/70">
                {t('diagnostics.stages')}
              </p>
              {spans.map(([name, ms]) => (
                <DiagnosticsRow
                  key={name}
                  label={formatSpanLabel(t, name)}
                  value={formatMs(t, ms)}
                />
              ))}
            </DiagnosticsGroup>
          )}
          {hasRetrievalShape ? (
            <DiagnosticsGroup>
              <DiagnosticsRow
                label={t('diagnostics.candidates')}
                value={
                  typeof diagnostics.candidateCount === 'number'
                    ? String(diagnostics.candidateCount)
                    : '—'
                }
              />
              <DiagnosticsRow
                label={t('diagnostics.topDistance')}
                value={
                  typeof diagnostics.topDistance === 'number'
                    ? diagnostics.topDistance.toFixed(4)
                    : '—'
                }
              />
            </DiagnosticsGroup>
          ) : null}
          <TokenUsage diagnostics={diagnostics} />
        </div>
      </details>
    </div>
  );
};

// The time and technical details, out of the way for students.
const AnswerDetails = ({
  diagnostics = NO_DIAGNOSTICS,
  inferenceModel,
  responseId,
  timing,
}: {
  diagnostics: Diagnostics;
  inferenceModel?: string;
  responseId?: string;
  timing: Timing;
}) => {
  const t = useT();

  return timing === undefined ? null : (
    <Popover>
      <PopoverTrigger asChild>
        <button
          aria-label={t('diagnostics.title')}
          className="inline-flex size-11 max-[380px]:w-10 max-[340px]:w-9 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:pointer-fine:size-8"
          data-testid="answer-details"
          title={t('diagnostics.title')}
          type="button"
        >
          <Ellipsis
            aria-hidden="true"
            className="size-4"
          />
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        aria-label={t('diagnostics.title')}
        className="max-h-(--radix-popover-content-available-height) w-auto min-w-[min(14rem,var(--radix-popover-content-available-width))] max-w-[min(20rem,var(--radix-popover-content-available-width))] overflow-y-auto overscroll-contain"
        collisionPadding={16}
      >
        <DiagnosticsCard
          diagnostics={diagnostics}
          inferenceModel={inferenceModel}
          timing={timing}
          traceId={responseId}
        />
      </PopoverContent>
    </Popover>
  );
};

export const MessageFooter = ({
  actions,
  diagnostics,
  inferenceModel,
  responseId,
  sources,
  timing,
}: {
  actions: ReactNode;
  diagnostics: Diagnostics;
  inferenceModel?: string;
  responseId?: string;
  sources: readonly RetrievedSource[];
  timing: Timing;
}) => {
  // Inside an answer the panel is shared with its `[N]` chips.
  const citations = useCitations();
  const shown = citations?.sources ?? sources;
  const [localOpen, setLocalOpen] = useState(false);
  const sourcesOpen = citations?.sourcesOpen ?? localOpen;
  const setSourcesOpen = citations?.setSourcesOpen ?? setLocalOpen;
  const panelId = useId();
  const count = sourceGroupCount(shown);
  const hasMeta = count > 0 || timing !== undefined;

  if (!hasMeta && (actions === undefined || actions === null)) {
    return null;
  }

  return (
    <div
      className="mt-2"
      data-testid="message-footer"
    >
      <div className="flex flex-wrap items-center gap-1 max-sm:gap-0">
        {actions}
        {hasMeta ? (
          // Hidden when the actions render nothing and it would lead the row.
          <span
            aria-hidden="true"
            className="mx-1 h-4 w-px bg-border first:hidden max-sm:mx-0"
          />
        ) : null}
        {count > 0 ? (
          <SourcesToggle
            count={count}
            onToggle={() => {
              if (!sourcesOpen) {
                /* eslint-disable camelcase -- PostHog event properties are snake_case. */
                analytics.capture('sources_opened', {
                  response_id: responseId,
                  source_count: count,
                });
                /* eslint-enable camelcase -- end of PostHog snake_case properties. */
              }
              setSourcesOpen(!sourcesOpen);
            }}
            open={sourcesOpen}
            panelId={panelId}
          />
        ) : null}
        <AnswerDetails
          diagnostics={diagnostics}
          inferenceModel={inferenceModel}
          responseId={responseId}
          timing={timing}
        />
      </div>
      {sourcesOpen && count > 0 ? (
        <SourcesPanel
          focusedRef={citations?.focusedRef ?? null}
          id={panelId}
          sources={shown}
        />
      ) : null}
    </div>
  );
};
