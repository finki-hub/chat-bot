'use client';

import {
  messageRemarkPlugins,
  MessageResponse,
  type MessageResponseProps,
} from '@/components/ai-elements/message';
import { CitationRef } from '@/components/chat/citations';
import { YearBar } from '@/components/chat/year-bar';
import {
  CITATION_TAG,
  remarkCitations,
  remarkRepeatedCitations,
} from '@/lib/citations';
import { FADE_WORD_TAG, remarkFadeWords } from '@/lib/fade-words';
import { type Translate } from '@/lib/i18n';
import { useT } from '@/lib/use-language';
import { useStreamedHere } from '@/lib/use-streamed-here';
import { remarkYearBars, YEAR_BAR_TAG } from '@/lib/year-bars';

const remarkPlugins = [
  ...messageRemarkPlugins,
  remarkCitations,
] satisfies NonNullable<MessageResponseProps['remarkPlugins']>;
// Bars wait for the whole answer: a half-written number would draw a wrong one.
// Repeated citations wait too, so no text moves while it is being read.
const finishedRemarkPlugins = [
  ...remarkPlugins,
  remarkRepeatedCitations,
  remarkYearBars,
] satisfies NonNullable<MessageResponseProps['remarkPlugins']>;
const fadingRemarkPlugins = [
  ...remarkPlugins,
  remarkFadeWords,
] satisfies NonNullable<MessageResponseProps['remarkPlugins']>;
// Words keep their elements after the last one: rebuilding the text would clear
// what the reader has selected.
const finishedFadingRemarkPlugins = [
  ...finishedRemarkPlugins,
  remarkFadeWords,
] satisfies NonNullable<MessageResponseProps['remarkPlugins']>;
// hast property names, which React receives as `data-ref` and the like.
const allowedTags = {
  [CITATION_TAG]: ['dataRef', 'dataRepeated'],
  [FADE_WORD_TAG]: [],
  [YEAR_BAR_TAG]: ['dataShare'],
};
// These are custom tags, outside the intrinsic-element keys Components lists.
const components = {
  [CITATION_TAG]: CitationRef,
  [YEAR_BAR_TAG]: YearBar,
} as NonNullable<MessageResponseProps['components']>;

// Excel splits a CSV on the separator of its own language, a semicolon for
// Macedonian; "auto" picks it from the browser's.
const controls = {
  table: { csvSeparator: 'auto' },
} satisfies NonNullable<MessageResponseProps['controls']>;
const tableTranslations = (t: Translate) =>
  ({
    close: t('table.close'),
    copied: t('table.copied'),
    copyTable: t('table.copy'),
    copyTableAsCsv: t('table.copyCsv'),
    copyTableAsMarkdown: t('table.copyMarkdown'),
    copyTableAsTsv: t('table.copyTsv'),
    downloadTable: t('table.download'),
    downloadTableAsCsv: t('table.downloadCsv'),
    downloadTableAsMarkdown: t('table.downloadMarkdown'),
    exitFullscreen: t('table.exitFullscreen'),
    tableFormatCsv: t('table.formatCsv'),
    viewFullscreen: t('table.fullscreen'),
  }) satisfies NonNullable<MessageResponseProps['translations']>;

// An assistant answer: Markdown whose `[N]` markers become source chips.
export const AnswerMarkdown = ({
  children,
  ...props
}: Omit<
  MessageResponseProps,
  'allowedTags' | 'components' | 'controls' | 'remarkPlugins' | 'translations'
>) => {
  const t = useT();

  const animating = props.isAnimating === true;
  const written = useStreamedHere(animating);
  const finishedPlugins = written
    ? finishedFadingRemarkPlugins
    : finishedRemarkPlugins;

  return (
    <MessageResponse
      {...props}
      allowedTags={allowedTags}
      // Streamdown pads every list item; long answers read better a bit tighter.
      // It also scrolls tables inside a short box; here they show all their rows.
      // Columns stay as wide as their longest word; a wide table scrolls sideways.
      className={`text-[0.9375rem] [&_li]:py-0.5 [&_[data-streamdown=table]]:wrap-break-word [&_[data-streamdown=table]_[data-streamdown=link]]:wrap-break-word [&_[data-streamdown=table-wrapper]>div]:max-h-none! ${props.className ?? ''}`}
      components={components}
      controls={controls}
      remarkPlugins={animating ? fadingRemarkPlugins : finishedPlugins}
      translations={tableTranslations(t)}
    >
      {children}
    </MessageResponse>
  );
};
