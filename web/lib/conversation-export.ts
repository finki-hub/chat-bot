import type { MyUIMessage } from '@/lib/api-types';

import { analytics } from '@/lib/analytics';
import {
  citationNumbering,
  renumberSources,
  renumberText,
} from '@/lib/citations';
import { type Translate } from '@/lib/i18n';
import { answerText, joinText } from '@/lib/message-parts';
import { withSourceList } from '@/lib/source-groups';

// The answer as the reader saw it: citations in reading order, then its sources.
const exportedAnswer = (t: Translate, message: MyUIMessage): null | string => {
  const text = answerText(message)?.trim();

  if (!text || message.metadata?.error !== undefined) {
    return null;
  }

  const sources = message.metadata?.sources ?? [];
  const numbering = citationNumbering(text, sources);

  return withSourceList(
    renumberText(text, numbering),
    renumberSources(sources, numbering),
    t('sources.title'),
  );
};

const exportedMessage = (t: Translate, message: MyUIMessage): null | string => {
  if (message.role === 'user') {
    const text = joinText(message).trim();

    return text ? `**${t('export.question')}**\n\n${text}` : null;
  }

  if (message.role !== 'assistant') {
    return null;
  }

  const answer = exportedAnswer(t, message);

  return answer === null ? null : `**${t('export.answer')}**\n\n${answer}`;
};

// Questions and answers only: reasoning, tool calls and failed answers stay out.
export const conversationMarkdown = (
  t: Translate,
  title: string,
  messages: readonly MyUIMessage[],
): string => {
  const body = messages
    .map((message) => exportedMessage(t, message))
    .filter((part) => part !== null)
    .join('\n\n---\n\n');

  return `# ${title}\n\n${body}\n`;
};

// Characters Windows, macOS or Linux reject in a file name.
const UNSAFE_FILE_NAME_CHARS = new Set([
  '"',
  '*',
  '/',
  ':',
  '<',
  '>',
  '?',
  '\\',
  '|',
]);
const DELETE_CODE = 127;
const FIRST_PRINTABLE_CODE = 32;

const safeFileNameChar = (char: string): string => {
  const code = char.codePointAt(0) ?? 0;

  return code === DELETE_CODE ||
    code < FIRST_PRINTABLE_CODE ||
    UNSAFE_FILE_NAME_CHARS.has(char)
    ? ' '
    : char;
};

const MAX_FILE_NAME_LENGTH = 80;
const REVOKE_DELAY_MS = 1_000;

export const exportFileName = (t: Translate, title: string): string => {
  const cleaned = Array.from(title, safeFileNameChar)
    .join('')
    .replaceAll(/\s+/gu, ' ')
    .trim();
  // Cut by code point, so an emoji is never split in half.
  const base = Array.from(cleaned)
    .slice(0, MAX_FILE_NAME_LENGTH)
    .join('')
    .trim();

  return `${base || t('conversation.untitled')}.md`;
};

export const downloadConversation = (
  t: Translate,
  title: string,
  messages: readonly MyUIMessage[],
): void => {
  const url = URL.createObjectURL(
    new Blob([conversationMarkdown(t, title, messages)], {
      type: 'text/markdown;charset=utf-8',
    }),
  );
  const link = document.createElement('a');
  link.href = url;
  link.download = exportFileName(t, title);
  // Safari and older Firefox only download from an attached link, and read the
  // file after the click returns, so the URL is released a moment later.
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, REVOKE_DELAY_MS);
};

export const exportConversation = (
  t: Translate,
  title: string,
  messages: readonly MyUIMessage[],
): void => {
  downloadConversation(t, title, messages);
  /* eslint-disable camelcase -- PostHog event properties are snake_case. */
  analytics.capture('conversation_exported', {
    message_count: messages.length,
  });
  /* eslint-enable camelcase -- end of PostHog snake_case properties. */
};
