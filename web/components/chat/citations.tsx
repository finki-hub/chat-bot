'use client';

import { posthog } from 'posthog-js';
import { type ReactNode, useMemo, useState } from 'react';

import type { RetrievedSource } from '@/lib/api-types';

import {
  CitationContext,
  type CitationState,
  useCitations,
} from '@/lib/citation-context';
import {
  citationNumbering,
  renumberSources,
  sourceForRef,
} from '@/lib/citations';
import { t } from '@/lib/i18n';

// One per answer: its `[N]` chips and its footer share the sources panel.
export const CitationProvider = ({
  children,
  sources: retrieved,
  text,
}: {
  children: ReactNode;
  sources: readonly RetrievedSource[];
  text: string;
}) => {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [focusedRef, setFocusedRef] = useState<null | number>(null);
  const numbering = useMemo(
    () => citationNumbering(text, retrieved),
    [retrieved, text],
  );
  const sources = useMemo(
    () => renumberSources(retrieved, numbering),
    [numbering, retrieved],
  );
  const value = useMemo<CitationState>(
    () => ({
      focusedRef,
      numbering,
      openSource: (ref) => {
        setSourcesOpen(true);
        setFocusedRef(ref);
      },
      setSourcesOpen: (open) => {
        setSourcesOpen(open);
        if (!open) {
          setFocusedRef(null);
        }
      },
      sources,
      sourcesOpen,
    }),
    [focusedRef, numbering, sources, sourcesOpen],
  );

  return <CitationContext value={value}>{children}</CitationContext>;
};

// The rendered `[N]` marker. Answers whose sources carry no numbers (older or
// Discord answers) keep the literal text; a number the panel cannot show is dropped.
export const CitationRef = ({
  'data-ref': rawRef,
}: {
  'data-ref'?: string;
}) => {
  const citations = useCitations();
  const retrievedRef = Number(rawRef);

  if (citations === null || !Number.isSafeInteger(retrievedRef)) {
    return <>{`[${rawRef ?? ''}]`}</>;
  }

  const ref = citations.numbering.get(retrievedRef);
  const source =
    ref === undefined ? undefined : sourceForRef(citations.sources, ref);

  if (ref === undefined || source === undefined) {
    return <>{citations.numbering.size > 0 ? null : `[${retrievedRef}]`}</>;
  }

  return (
    <button
      aria-label={`${t('sources.cite')} ${ref}: ${source.title}`}
      className="relative ml-0.5 inline-flex h-4 min-w-4 -translate-y-0.5 before:content-[attr(data-number)] after:absolute after:-inset-2 after:content-[''] items-center justify-center rounded-full bg-muted px-1 align-middle text-[10px] font-medium leading-none tabular-nums text-muted-foreground transition-colors hover:bg-primary/15 hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      // Drawn by the stylesheet, so an exported table's cells leave it out.
      data-number={ref}
      data-testid="citation"
      onClick={() => {
        /* eslint-disable camelcase -- PostHog event properties are snake_case. */
        posthog.capture('citation_clicked', {
          citation_ref: ref,
          source_count: citations.sources.length,
        });
        /* eslint-enable camelcase -- end of PostHog snake_case properties. */
        citations.openSource(ref);
      }}
      title={source.title}
      type="button"
    />
  );
};
