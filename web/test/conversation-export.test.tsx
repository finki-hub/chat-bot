import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { MyUIMessage, RetrievedSource } from '@/lib/api-types';

import { ExportConversationButton } from '@/components/chat/export-conversation-button';
import {
  conversationMarkdown,
  exportFileName,
} from '@/lib/conversation-export';
import { translators } from '@/lib/i18n';

const t = translators.mk;

vi.mock('@/lib/analytics', () => ({
  analytics: { capture: vi.fn<() => void>() },
}));

const source = (ref: number, title: string, url: string): RetrievedSource => ({
  id: `s${ref}`,
  kind: 'faq',
  links: [{ label: title, url }],
  ref,
  title,
});

const QUESTION: MyUIMessage = {
  id: 'q1',
  parts: [{ text: 'Колку чини уписот?', type: 'text' }],
  role: 'user',
};
const ANSWER: MyUIMessage = {
  id: 'a1',
  metadata: {
    responseId: 'r1',
    sources: [
      source(1, 'Школарина', 'https://finki.ukim.mk/fee'),
      source(2, 'Упис', 'https://finki.ukim.mk/upis'),
    ],
  },
  parts: [
    { state: 'done', text: 'размислување', type: 'reasoning' },
    {
      text: 'Уписот чини 200 денари [2], а школарината 6000 [1].',
      type: 'text',
    },
  ],
  role: 'assistant',
};
const FAILED: MyUIMessage = {
  id: 'a2',
  metadata: { error: { code: 'agent_error', message: 'x' } },
  parts: [{ text: 'Делумен одговор', type: 'text' }],
  role: 'assistant',
};

describe('conversationMarkdown', () => {
  it('keeps questions and answers, renumbers citations and lists sources', () => {
    expect(
      conversationMarkdown(t, 'Упис', [QUESTION, ANSWER, QUESTION, FAILED]),
    ).toBe(
      [
        '# Упис',
        '',
        '**Прашање**',
        '',
        'Колку чини уписот?',
        '',
        '---',
        '',
        '**Одговор**',
        '',
        'Уписот чини 200 денари [1], а школарината 6000 [2].',
        '',
        'Извори:',
        '[1] Упис: https://finki.ukim.mk/upis',
        '[2] Школарина: https://finki.ukim.mk/fee',
        '',
        '---',
        '',
        '**Прашање**',
        '',
        'Колку чини уписот?',
        '',
      ].join('\n'),
    );
  });
});

describe('exportFileName', () => {
  it.each([
    ['Упис: рокови / цени?', 'Упис рокови цени.md'],
    [' '.repeat(3), 'Разговор.md'],
    ['а'.repeat(120), `${'а'.repeat(80)}.md`],
    [`${'а'.repeat(79)}😀x`, `${'а'.repeat(79)}😀.md`],
  ])('%j becomes %j', (title, expected) => {
    expect(exportFileName(t, title)).toBe(expected);
  });
});

describe('ExportConversationButton', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('downloads the conversation as a Markdown file', () => {
    vi.useFakeTimers();
    const createObjectURL = vi
      .spyOn(URL, 'createObjectURL')
      .mockReturnValue('blob:export');
    const revokeObjectURL = vi
      .spyOn(URL, 'revokeObjectURL')
      .mockReturnValue(undefined);
    const attachedOnClick: boolean[] = [];
    const click = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(function (this: HTMLAnchorElement) {
        attachedOnClick.push(this.isConnected);
      });
    render(
      <ExportConversationButton
        messages={[QUESTION, ANSWER]}
        title="Упис"
      />,
    );

    fireEvent.click(
      screen.getByRole('button', { name: 'Преземи го разговорот' }),
    );

    expect(createObjectURL).toHaveBeenCalledOnce();
    expect(click).toHaveBeenCalledOnce();
    expect(click.mock.contexts[0]).toHaveProperty('download', 'Упис.md');
    // Attached while clicked, removed afterwards.
    expect(attachedOnClick).toStrictEqual([true]);
    expect(click.mock.contexts[0]).toHaveProperty('isConnected', false);
    expect(revokeObjectURL).not.toHaveBeenCalled();

    vi.runAllTimers();

    expect(revokeObjectURL).toHaveBeenCalledWith('blob:export');
  });

  it('is disabled for an empty conversation or while an answer streams', () => {
    const { rerender } = render(
      <ExportConversationButton
        messages={[]}
        title="Нов"
      />,
    );

    expect(
      screen.getByRole('button', { name: 'Преземи го разговорот' }),
    ).toBeDisabled();

    rerender(
      <ExportConversationButton
        disabled
        messages={[QUESTION]}
        title="Нов"
      />,
    );

    expect(
      screen.getByRole('button', { name: 'Преземи го разговорот' }),
    ).toBeDisabled();
  });
});
