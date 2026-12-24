'use client';

import {
  messageRemarkPlugins,
  MessageResponse,
  type MessageResponseProps,
} from '@/components/ai-elements/message';
import { CitationRef } from '@/components/chat/citations';
import { YearBar } from '@/components/chat/year-bar';
import { CITATION_TAG, remarkCitations } from '@/lib/citations';
import { t } from '@/lib/i18n';
import { remarkYearBars, YEAR_BAR_TAG } from '@/lib/year-bars';

const remarkPlugins = [
  ...messageRemarkPlugins,
  remarkCitations,
] satisfies NonNullable<MessageResponseProps['remarkPlugins']>;
// Bars wait for the whole answer: a half-written number would draw a wrong one.
const finishedRemarkPlugins = [
  ...remarkPlugins,
  remarkYearBars,
] satisfies NonNullable<MessageResponseProps['remarkPlugins']>;
// hast property names, which React receives as `data-ref` and `data-share`.
const allowedTags = {
  [CITATION_TAG]: ['dataRef'],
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
// No stagger: words that arrive together show together, so nothing is held back.
const ANIMATED = {
  animation: 'fadeIn',
  duration: 200,
  stagger: 0,
} satisfies MessageResponseProps['animated'];
const translations = {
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
} satisfies NonNullable<MessageResponseProps['translations']>;

// An assistant answer: Markdown whose `[N]` markers become source chips.
export const AnswerMarkdown = ({
  children,
  ...props
}: Omit<
  MessageResponseProps,
  'allowedTags' | 'components' | 'controls' | 'remarkPlugins' | 'translations'
>) => (
  <MessageResponse
    {...props}
    allowedTags={allowedTags}
    animated={props.isAnimating === true ? ANIMATED : false}
    // Streamdown pads every list item; long answers read better a bit tighter.
    // It also scrolls tables inside a short box; here they show all their rows.
    // Columns stay as wide as their longest word; a wide table scrolls sideways.
    className={`text-[15px] [&_li]:py-0.5 [&_[data-streamdown=table]]:wrap-break-word [&_[data-streamdown=table]_[data-streamdown=link]]:wrap-break-word [&_[data-streamdown=table-wrapper]>div]:max-h-none! ${props.className ?? ''}`}
    components={components}
    controls={controls}
    remarkPlugins={
      props.isAnimating === true ? remarkPlugins : finishedRemarkPlugins
    }
    translations={translations}
  >
    {children}
  </MessageResponse>
);
