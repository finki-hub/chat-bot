'use client';

import { type ReactNode, useMemo, useRef, useState } from 'react';

import type { RetrievedSource } from '@/lib/api-types';

import { SourcePreview } from '@/components/chat/source-cards';
import { Button } from '@/components/ui/button';
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from '@/components/ui/popover';
import { analytics } from '@/lib/analytics';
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
import { useT } from '@/lib/use-language';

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
  'data-repeated': repeated,
}: {
  'data-ref'?: string;
  // Cited again right after; `spaced` when the space before it was taken out.
  'data-repeated'?: string;
}) => {
  const t = useT();

  const citations = useCitations();
  const [previewOpen, setPreviewOpen] = useState(false);
  const chipRef = useRef<HTMLButtonElement>(null);
  const retrievedRef = Number(rawRef);
  const literal = `${repeated === 'spaced' ? ' ' : ''}[${rawRef ?? ''}]`;

  if (citations === null || !Number.isSafeInteger(retrievedRef)) {
    return <>{literal}</>;
  }

  const ref = citations.numbering.get(retrievedRef);
  const source =
    ref === undefined ? undefined : sourceForRef(citations.sources, ref);

  if (ref === undefined || source === undefined) {
    return <>{citations.numbering.size > 0 ? null : literal}</>;
  }

  if (repeated !== undefined) {
    return null;
  }

  const [first, ...rest] = citations.sources.filter(
    (candidate) => candidate.ref === ref,
  );

  return (
    <Popover
      onOpenChange={(open) => {
        setPreviewOpen(open);
        if (open) {
          /* eslint-disable camelcase -- PostHog event properties are snake_case. */
          analytics.capture('citation_clicked', {
            citation_ref: ref,
            source_count: citations.sources.length,
          });
          /* eslint-enable camelcase -- end of PostHog snake_case properties. */
        }
      }}
      open={previewOpen}
    >
      <PopoverTrigger asChild>
        <button
          aria-label={`${t('sources.cite')} ${ref}: ${source.title}`}
          className="relative ml-0.5 inline-flex h-4 min-w-4 -translate-y-0.5 before:content-[attr(data-number)] after:absolute after:-inset-2 after:content-[''] items-center justify-center rounded-full bg-muted px-1 align-middle text-[0.625rem] font-medium leading-none tabular-nums text-muted-foreground transition-colors hover:bg-primary/15 hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          // Drawn by the stylesheet, so an exported table's cells leave it out.
          data-number={ref}
          data-testid="citation"
          ref={chipRef}
          title={source.title}
          type="button"
        />
      </PopoverTrigger>
      <PopoverContent
        aria-label={`${t('sources.cite')} ${ref}`}
        className="max-h-(--radix-popover-content-available-height) w-80 max-w-[calc(100vw-1.5rem)] overflow-y-auto p-3"
        collisionPadding={12}
        data-testid="citation-preview"
        onCloseAutoFocus={(event) => {
          // A plain focus would scroll back from the card just opened.
          event.preventDefault();
          chipRef.current?.focus({ preventScroll: true });
        }}
      >
        {first === undefined ? null : (
          <SourcePreview sources={[first, ...rest]} />
        )}
        <Button
          className="mt-1 min-h-11 px-0 text-xs sm:pointer-fine:min-h-8"
          onClick={() => {
            setPreviewOpen(false);
            citations.openSource(ref);
          }}
          size="sm"
          type="button"
          variant="link"
        >
          {t('sources.showAll')}
        </Button>
      </PopoverContent>
    </Popover>
  );
};
