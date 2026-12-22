'use client';

import {
  messageRemarkPlugins,
  MessageResponse,
  type MessageResponseProps,
} from '@/components/ai-elements/message';
import { CitationRef } from '@/components/chat/citations';
import { CITATION_TAG, remarkCitations } from '@/lib/citations';
import { t } from '@/lib/i18n';

const remarkPlugins = [
  ...messageRemarkPlugins,
  remarkCitations,
] satisfies NonNullable<MessageResponseProps['remarkPlugins']>;
// hast property name, which React receives as `data-ref`.
const allowedTags = { [CITATION_TAG]: ['dataRef'] };
// `cite-ref` is a custom tag, outside the intrinsic-element keys Components lists.
const components = {
  [CITATION_TAG]: CitationRef,
} as NonNullable<MessageResponseProps['components']>;

// Excel splits a CSV on the separator of its own language, a semicolon for
// Macedonian; "auto" picks it from the browser's.
const controls = {
  table: { csvSeparator: 'auto' },
} satisfies NonNullable<MessageResponseProps['controls']>;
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
    // Streamdown pads every list item; long answers read better a bit tighter.
    className={`text-[15px] [&_li]:py-0.5 ${props.className ?? ''}`}
    components={components}
    controls={controls}
    remarkPlugins={remarkPlugins}
    translations={translations}
  >
    {children}
  </MessageResponse>
);
