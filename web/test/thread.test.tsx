import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeAll, describe, expect, it, vi } from 'vitest';

import type { MyUIMessage } from '@/lib/api-types';

import { AssistantMessage, MessageError } from '@/components/chat/message';
import { Thread } from '@/components/chat/thread';
import { ResizeObserverStub } from '@/test/helpers/dom-stubs';

beforeAll(() => {
  vi.stubGlobal('ResizeObserver', ResizeObserverStub);
});

const SEARCHING = '🔍 Пребарувам…';
const PREAMBLE = 'Дозволете да проверам во базата…';
const ANSWER = 'Испитите се во јануари.';
const ARIA_EXPANDED = 'aria-expanded';
const ANSWER_TEXT_TESTID = 'answer-text';
const ACTIVITY_LINE_TESTID = 'activity-line';
const CHUNK_SOURCE_TITLE = 'Статут на ФИНКИ · Член 12';
const CHUNK_SOURCE_TITLE_RE = /Статут на ФИНКИ · Член 12/u;
const FIRST_SOURCE_TITLE = 'Прв извор';
const SECOND_SOURCE_TITLE = 'Втор извор';
const THIRD_SOURCE_TITLE = 'Трет извор';
const SHOW_SOURCES_LABEL = 'Прикажи извори';
const HIDE_SOURCES_LABEL = 'Сокриј извори';
const RETRY_LABEL = 'Обиди се повторно';
const SPONSORED_RESET_TEXT = '18 јул. 2026, 14:00.';
const TIMING_TESTID = 'message-timing';

const assistantWithParts = (parts: MyUIMessage['parts']): MyUIMessage => ({
  id: 'a1',
  metadata: {},
  parts,
  role: 'assistant',
});

const userMessage = (text: string): MyUIMessage => ({
  id: 'u1',
  metadata: {},
  parts: [{ text, type: 'text' }],
  role: 'user',
});

const hasText =
  (needle: string) =>
  (_content: string, element: Element | null): boolean =>
    (element?.textContent.includes(needle) ?? false) &&
    [...(element?.children ?? [])].every(
      (child) => !child.textContent.includes(needle),
    );

// Collapsed sources keep only the title preview chips, not the cards.
const expectSourceCardsClosed = () => {
  expect(screen.getByTestId('message-sources').querySelector('ul')).toBeNull();
};

describe('AssistantMessage', () => {
  it('renders only the LAST text part (preamble drop)', () => {
    const msg = assistantWithParts([
      { text: 'Барам во базата…', type: 'text' },
      { text: 'Конечниот одговор е тука.', type: 'text' },
    ]);
    render(<AssistantMessage message={msg} />);

    expect(screen.getByTestId(ANSWER_TEXT_TESTID)).toHaveTextContent(
      'Конечниот одговор е тука.',
    );
    expect(
      screen.queryByText(hasText('Барам во базата…')),
    ).not.toBeInTheDocument();
  });

  it('shows the search chip when a status is active and no text yet', () => {
    const msg = assistantWithParts([]);
    render(
      <AssistantMessage
        message={msg}
        statusPart={{ label: SEARCHING }}
      />,
    );

    expect(screen.getByRole('status')).toHaveTextContent('Пребарување…');
  });

  it('hides the search chip once answer text has arrived', () => {
    const msg = assistantWithParts([{ text: 'Одговор', type: 'text' }]);
    render(
      <AssistantMessage
        message={msg}
        statusPart={{ label: SEARCHING }}
      />,
    );

    expect(screen.queryByRole('status')).not.toBeInTheDocument();
  });

  it('suppresses a pre-tool preamble while streaming with an active status', () => {
    const msg = assistantWithParts([{ text: PREAMBLE, type: 'text' }]);
    render(
      <AssistantMessage
        message={msg}
        pending
        statusPart={{ label: SEARCHING }}
      />,
    );

    expect(screen.queryByText(hasText(PREAMBLE))).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('Пребарување…');
  });

  it('shows the answer (not the preamble) once the answer part has started', () => {
    const msg = assistantWithParts([
      { text: PREAMBLE, type: 'text' },
      { text: ANSWER, type: 'text' },
    ]);
    render(
      <AssistantMessage
        message={msg}
        pending
        statusPart={{ label: SEARCHING }}
      />,
    );

    expect(screen.getByText(hasText(ANSWER))).toBeInTheDocument();
    expect(screen.queryByText(hasText(PREAMBLE))).not.toBeInTheDocument();
  });

  it('streams a reset answer when the status has cleared and only the answer part remains', () => {
    const msg = assistantWithParts([{ text: ANSWER, type: 'text' }]);
    render(
      <AssistantMessage
        message={msg}
        pending
      />,
    );

    expect(screen.getByTestId(ANSWER_TEXT_TESTID)).toHaveTextContent(ANSWER);
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
  });

  it('renders a stepper when the status has a stage', () => {
    const msg = assistantWithParts([]);
    render(
      <AssistantMessage
        message={msg}
        pending
        statusPart={{
          label: SEARCHING,
          stage: 'retrieve',
          tool: 'search_documents',
        }}
      />,
    );

    expect(screen.getByTestId('search-stepper')).toBeInTheDocument();
    expect(screen.getByText('Пребарување низ изворите…')).toBeInTheDocument();
  });

  it('advances the stepper to the generate stage after the status resets', () => {
    const msg = assistantWithParts([]);
    const { rerender } = render(
      <AssistantMessage
        message={msg}
        pending
        statusPart={{
          label: SEARCHING,
          stage: 'context',
          tool: 'search_documents',
        }}
      />,
    );

    expect(screen.getByText('Подготовка на изворите…')).toBeInTheDocument();

    rerender(
      <AssistantMessage
        message={msg}
        pending
        statusPart={undefined}
      />,
    );

    expect(screen.getByText('Пишување на одговорот…')).toBeInTheDocument();
  });

  it('does not claim to write the answer before any search', () => {
    render(
      <AssistantMessage
        message={assistantWithParts([])}
        pending
      />,
    );

    expect(screen.queryByTestId('search-stepper')).not.toBeInTheDocument();
    expect(screen.getByTestId(ACTIVITY_LINE_TESTID)).toBeInTheDocument();
  });

  it('streams the answer in the no-reset pipeline path (a stage status stays active)', () => {
    // The retrieval pipeline keeps a `stage` status active through generation (no
    // reset is sent), so the real answer must stream under it rather than be
    // suppressed as a pre-tool preamble.
    const msg = assistantWithParts([{ text: ANSWER, type: 'text' }]);
    render(
      <AssistantMessage
        message={msg}
        pending
        statusPart={{ label: SEARCHING, stage: 'context' }}
      />,
    );

    expect(screen.getByTestId(ANSWER_TEXT_TESTID)).toHaveTextContent(ANSWER);
  });

  it('advances the stepper to generate when reasoning begins at the context stage', () => {
    const msg = assistantWithParts([
      { text: 'Размислувам…', type: 'reasoning' },
    ]);
    render(
      <AssistantMessage
        message={msg}
        pending
        statusPart={{ label: SEARCHING, stage: 'context' }}
      />,
    );

    expect(screen.getByText('Пишување на одговорот…')).toBeInTheDocument();
  });

  it('renders safe generic guidance and Retry for an agent error', () => {
    const onRetry = vi.fn<() => void>();
    const msg = assistantWithParts([]);
    const rawMessage = 'provider secret: https://secret.invalid';

    render(
      <AssistantMessage
        errorPart={{ code: 'agent_error', message: rawMessage }}
        message={msg}
        onRetry={onRetry}
      />,
    );

    const alert = screen.getByRole('alert');

    expect(alert).toHaveTextContent(
      'Се случи неочекувана грешка. Обиди се повторно.',
    );
    expect(alert).not.toHaveTextContent(rawMessage);

    screen.getByRole('button', { name: RETRY_LABEL }).click();

    expect(onRetry).toHaveBeenCalledOnce();
  });

  it('renders safe credential guidance and opens credential management', async () => {
    const onManageCredentials = vi.fn<() => void>();
    const rawMessage = 'provider detail: leaked credential state';
    const user = userEvent.setup();

    render(
      <MessageError
        errorPart={{ code: 'credential_required', message: rawMessage }}
        onManageCredentials={onManageCredentials}
        onRetry={vi.fn<() => void>()}
      />,
    );

    const alert = screen.getByRole('alert');

    expect(alert).toHaveTextContent('За избраниот модел е потребен API клуч.');
    expect(alert).not.toHaveTextContent(rawMessage);

    expect(screen.queryByRole('button', { name: RETRY_LABEL })).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Додај API клуч' }));

    expect(onManageCredentials).toHaveBeenCalledOnce();
  });

  it('shows a soft notice (no Retry) for an interrupted error', () => {
    const msg = assistantWithParts([{ text: 'Делумен одговор', type: 'text' }]);
    render(
      <AssistantMessage
        errorPart={{ code: 'interrupted', message: 'прекинато' }}
        message={msg}
      />,
    );

    expect(screen.getByTestId(ANSWER_TEXT_TESTID)).toHaveTextContent(
      'Делумен одговор',
    );
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Одговорот е прекинат поради грешка и можеби е нецелосен.',
    );
    expect(
      screen.queryByRole('button', { name: RETRY_LABEL }),
    ).not.toBeInTheDocument();
  });

  it('renders safe sponsored quota guidance with one recovery action', async () => {
    const onManageCredentials = vi.fn<() => void>();
    const rawMessage = 'provider secret: https://attacker.invalid';
    const user = userEvent.setup();

    render(
      <MessageError
        errorPart={{
          code: 'free_quota_exhausted',
          message: rawMessage,
          // eslint-disable-next-line camelcase -- mirrors the SSE wire contract.
          resets_at: '2026-07-18T12:00:00Z',
        }}
        onManageCredentials={onManageCredentials}
      />,
    );

    const alert = screen.getByRole('alert');

    expect(alert).not.toHaveTextContent(rawMessage);
    expect(alert).not.toHaveTextContent('2026-07-18T12:00:00Z');
    expect(alert).toHaveTextContent('Бесплатната квота е искористена.');
    expect(alert).toHaveTextContent(SPONSORED_RESET_TEXT);

    expect(
      screen.getByRole('button', { name: 'Додај API клуч' }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: 'Почекај до ресетирањето' }),
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Додај API клуч' }));

    expect(onManageCredentials).toHaveBeenCalledOnce();
  });

  it('formats sponsored quota rollover in Skopje time', () => {
    render(
      <MessageError
        errorPart={{
          code: 'free_quota_exhausted',
          message: 'safe detail',
          // eslint-disable-next-line camelcase -- mirrors the SSE wire contract.
          resets_at: '2026-07-18T22:30:00Z',
        }}
      />,
    );

    expect(screen.getByRole('alert')).toHaveTextContent('19 јул. 2026, 00:30.');
  });

  it.each([
    [
      'free_tier_unavailable' as const,
      'Бесплатниот модел е привремено недостапен.',
    ],
    [
      'sponsored_request_in_progress' as const,
      'Барањето за бесплатниот модел е веќе во тек. Почекај да заврши.',
    ],
    [
      'no_answer' as const,
      'Не е пронајден одговор. Обиди се да го преформулираш прашањето.',
    ],
  ])(
    'renders safe guidance for %s without retry or raw backend text',
    (code, copy) => {
      const rawMessage = 'provider detail: do not show this';

      render(
        <MessageError
          errorPart={{ code, message: rawMessage }}
          onRetry={vi.fn<() => void>()}
        />,
      );

      const alert = screen.getByRole('alert');

      expect(alert).toHaveTextContent(copy);
      expect(alert).not.toHaveTextContent(rawMessage);

      expect(screen.queryByRole('button', { name: RETRY_LABEL })).toBeNull();
    },
  );

  it('renders a timing footnote when finished with timing metadata', () => {
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: { timing: { totalMs: 2_345, ttftMs: 1_200 } },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    render(<AssistantMessage message={msg} />);

    const footnote = screen.getByTestId(TIMING_TESTID);

    // The row shows the total; the first token is in the hover title.
    expect(footnote).toHaveTextContent('2.3s');
    expect(footnote).not.toHaveTextContent('почеток за');
    expect(footnote).toHaveAttribute('title', '2.3s, почеток за 1.2s');
  });

  it('omits the first-token part when ttft is unknown', () => {
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: { timing: { totalMs: 500, ttftMs: null } },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    render(<AssistantMessage message={msg} />);

    const footnote = screen.getByTestId(TIMING_TESTID);

    expect(footnote).toHaveTextContent('500ms');
    expect(footnote).not.toHaveTextContent('почеток за');
  });

  it('renders the footnote as a hover trigger when diagnostics are present', () => {
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: {
        diagnostics: {
          serverTotalMs: 1_234,
          tokens: { input: 10, output: 20, total: 30 },
        },
        timing: { totalMs: 2_345, ttftMs: 1_200 },
      },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    render(<AssistantMessage message={msg} />);

    const footnote = screen.getByTestId(TIMING_TESTID);

    expect(footnote.tagName).toBe('BUTTON');
    expect(footnote).toHaveTextContent('2.3s');
  });

  it('opens a source set on request and keeps its links touchable', async () => {
    const user = userEvent.setup();
    const chunkSnippet =
      'Правилата за запишување и заверка на семестарот се наведени во овој член со повеќе детали. Вториот став содржи дополнителни детали што треба да се прикажат кога картичката е отворена.';
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: {
        sources: [
          {
            id: 'q1',
            kind: 'faq',
            links: [
              { label: 'iKnow', url: 'https://iknow.ukim.mk/' },
              { label: 'ФИНКИ', url: 'https://www.finki.ukim.mk/' },
            ],
            snippet: 'Уписот се прави преку iKnow.',
            title: 'Упис',
          },
          {
            chunkIndex: 4,
            id: 'c1',
            kind: 'chunk',
            links: [
              {
                label: 'Статут на ФИНКИ',
                url: 'https://raw.githubusercontent.com/finki-hub/documents/main/raw/statut_i_delovnik.pdf',
              },
            ],
            section: 'Член 12',
            snippet: chunkSnippet,
            title: 'Статут на ФИНКИ',
          },
        ],
      },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };

    render(<AssistantMessage message={msg} />);
    await user.click(screen.getByRole('button', { name: SHOW_SOURCES_LABEL }));

    const sources = screen.getByTestId('message-sources');
    const toggle = screen.getByRole('button', { name: HIDE_SOURCES_LABEL });

    expect(sources).toHaveTextContent('Извори');
    expect(sources).toHaveTextContent('2');
    expect(toggle).toHaveAttribute(ARIA_EXPANDED, 'true');
    expect(toggle).toHaveClass('min-h-11', 'pointer-fine:min-h-8');
    expect(screen.getByText('Упис')).toBeInTheDocument();
    expect(screen.getByText(CHUNK_SOURCE_TITLE)).toBeInTheDocument();

    const chunkButton = screen.getByRole('button', {
      name: CHUNK_SOURCE_TITLE_RE,
    });
    const chunkText = screen.getByText(chunkSnippet);
    const chunkPanel = document.querySelector(
      `#${chunkButton.getAttribute('aria-controls') ?? ''}`,
    );

    expect(chunkButton).toHaveAttribute(ARIA_EXPANDED, 'false');
    expect(chunkButton).toHaveClass('min-h-11', 'pointer-fine:min-h-0');
    expect(chunkPanel).toHaveAttribute('aria-hidden', 'true');
    expect(chunkPanel).toHaveClass('line-clamp-2');
    expect(chunkText).toBeInTheDocument();

    await user.click(chunkButton);

    expect(chunkButton).toHaveAttribute(ARIA_EXPANDED, 'true');
    expect(chunkPanel).not.toHaveAttribute('aria-hidden');
    expect(chunkPanel).not.toHaveClass('line-clamp-2');
    expect(chunkPanel).toHaveClass('whitespace-pre-wrap');

    const iKnowLink = screen.getByRole('link', { name: 'Врска: iKnow' });
    const finkiLink = screen.getByRole('link', { name: 'Врска: ФИНКИ' });
    const documentLink = screen.getByRole('link', {
      name: 'Врска: Статут на ФИНКИ',
    });

    expect(iKnowLink).toHaveAttribute('href', 'https://iknow.ukim.mk/');
    expect(iKnowLink).toHaveClass('min-h-11', 'pointer-fine:min-h-0');
    expect(finkiLink).toHaveAttribute('href', 'https://www.finki.ukim.mk/');
    expect(documentLink).toHaveAttribute(
      'href',
      'https://raw.githubusercontent.com/finki-hub/documents/main/raw/statut_i_delovnik.pdf',
    );

    await user.click(screen.getByRole('button', { name: HIDE_SOURCES_LABEL }));

    expect(
      screen.getByRole('button', { name: SHOW_SOURCES_LABEL }),
    ).toHaveAttribute(ARIA_EXPANDED, 'false');

    expectSourceCardsClosed();
  });

  it('keeps a small source set closed when the answer finishes', () => {
    const message: MyUIMessage = {
      id: 'a1',
      metadata: {
        sources: [
          { id: 'q1', kind: 'faq', title: FIRST_SOURCE_TITLE },
          { id: 'q2', kind: 'faq', title: SECOND_SOURCE_TITLE },
        ],
      },
      parts: [{ text: 'Одговорот сè уште се генерира.', type: 'text' }],
      role: 'assistant',
    };
    const view = render(
      <AssistantMessage
        message={message}
        pending
      />,
    );

    expect(
      screen.getByRole('button', { name: SHOW_SOURCES_LABEL }),
    ).toHaveAttribute(ARIA_EXPANDED, 'false');

    view.rerender(<AssistantMessage message={message} />);

    expect(
      screen.getByRole('button', { name: SHOW_SOURCES_LABEL }),
    ).toHaveAttribute(ARIA_EXPANDED, 'false');

    expectSourceCardsClosed();
  });

  it('keeps larger source sets collapsed until requested', () => {
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: {
        sources: [
          { id: 'q1', kind: 'faq', title: FIRST_SOURCE_TITLE },
          { id: 'q2', kind: 'faq', title: SECOND_SOURCE_TITLE },
          { id: 'q3', kind: 'faq', title: THIRD_SOURCE_TITLE },
        ],
      },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };

    render(<AssistantMessage message={msg} />);

    expect(
      screen.getByRole('button', { name: SHOW_SOURCES_LABEL }),
    ).toHaveAttribute(ARIA_EXPANDED, 'false');

    expectSourceCardsClosed();
  });

  it('keeps a larger source set collapsed when metadata arrives after text', () => {
    const emptyMessage: MyUIMessage = {
      id: 'a1',
      metadata: { sources: [] },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    const loadedMessage: MyUIMessage = {
      ...emptyMessage,
      metadata: {
        sources: [
          { id: 'q1', kind: 'faq', title: FIRST_SOURCE_TITLE },
          { id: 'q2', kind: 'faq', title: SECOND_SOURCE_TITLE },
          { id: 'q3', kind: 'faq', title: THIRD_SOURCE_TITLE },
        ],
      },
    };
    const view = render(<AssistantMessage message={emptyMessage} />);

    view.rerender(<AssistantMessage message={loadedMessage} />);

    expect(
      screen.getByRole('button', { name: SHOW_SOURCES_LABEL }),
    ).toHaveAttribute(ARIA_EXPANDED, 'false');

    expectSourceCardsClosed();
  });

  it('keeps an opened source set open as it grows', () => {
    const smallMessage: MyUIMessage = {
      id: 'a1',
      metadata: {
        sources: [
          { id: 'q1', kind: 'faq', title: FIRST_SOURCE_TITLE },
          { id: 'q2', kind: 'faq', title: SECOND_SOURCE_TITLE },
        ],
      },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    const largeMessage: MyUIMessage = {
      ...smallMessage,
      metadata: {
        sources: [
          { id: 'q1', kind: 'faq', title: FIRST_SOURCE_TITLE },
          { id: 'q2', kind: 'faq', title: SECOND_SOURCE_TITLE },
          { id: 'q3', kind: 'faq', title: THIRD_SOURCE_TITLE },
        ],
      },
    };
    const view = render(<AssistantMessage message={smallMessage} />);

    fireEvent.click(screen.getByRole('button', { name: SHOW_SOURCES_LABEL }));
    view.rerender(<AssistantMessage message={largeMessage} />);

    expect(
      screen.getByRole('button', { name: HIDE_SOURCES_LABEL }),
    ).toHaveAttribute(ARIA_EXPANDED, 'true');
    expect(screen.getByText(THIRD_SOURCE_TITLE)).toBeInTheDocument();
  });

  it('reveals the model, trace ID, and throughput rows in the diagnostics popover', async () => {
    const user = userEvent.setup();
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: {
        // 30 output tokens over a 1.5s window → 20 tok/s.
        diagnostics: {
          cost: { inputUsd: 0.00003, outputUsd: 0.00045, totalUsd: 0.00048 },
          serverTotalMs: 1_700,
          serverTtftMs: 200,
          tokens: { input: 10, output: 30, total: 40 },
        },
        inferenceModel: 'claude-sonnet-4-6',
        responseId: '00000000-0000-4000-8000-000000000123',
        timing: { totalMs: 2_000, ttftMs: 200 },
      },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    render(<AssistantMessage message={msg} />);

    await user.hover(screen.getByTestId(TIMING_TESTID));

    await expect(screen.findByText('модел')).resolves.toBeInTheDocument();
    expect(screen.getByText('claude-sonnet-4-6')).toBeInTheDocument();
    expect(screen.getByText('trace ID')).toBeInTheDocument();
    expect(
      screen.getByText('00000000-0000-4000-8000-000000000123'),
    ).toBeInTheDocument();
    expect(screen.getByText('брзина (ток./сек)')).toBeInTheDocument();
    expect(screen.getByText('20')).toBeInTheDocument();
    expect(screen.getByText('цена')).toBeInTheDocument();
    expect(screen.getByText('$0.000480')).toBeInTheDocument();
  });

  it('keeps the footnote a plain element when diagnostics are absent', () => {
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: { timing: { totalMs: 500, ttftMs: null } },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    render(<AssistantMessage message={msg} />);

    expect(screen.getByTestId(TIMING_TESTID).tagName).toBe('DIV');
  });

  it('keeps the timing footnote on a finished answer while a newer message streams', () => {
    // In the submit→first-token window the previous answer is briefly the last
    // assistant and receives pending; its timing is final and must stay visible.
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: { timing: { totalMs: 2_345, ttftMs: 1_200 } },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    render(
      <AssistantMessage
        message={msg}
        pending
      />,
    );

    expect(screen.getByTestId(TIMING_TESTID)).toBeInTheDocument();
  });

  it('shows no timing footnote on a message that is still generating', () => {
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: {},
      parts: [{ text: 'Пишувам…', type: 'text' }],
      role: 'assistant',
    };
    render(
      <AssistantMessage
        message={msg}
        pending
      />,
    );

    expect(screen.queryByTestId(TIMING_TESTID)).toBeNull();
  });

  it('puts the timing on the actions row so finishing does not move it', () => {
    const msg: MyUIMessage = {
      id: 'a1',
      metadata: { timing: { totalMs: 2_345, ttftMs: 1_200 } },
      parts: [{ text: 'Готово', type: 'text' }],
      role: 'assistant',
    };
    render(
      <AssistantMessage
        actions={<div data-testid="actions-stub" />}
        message={msg}
      />,
    );

    expect(screen.getByTestId(TIMING_TESTID).parentElement).toBe(
      screen.getByTestId('actions-stub').parentElement,
    );
  });
});

describe('Thread source disclosure', () => {
  it('keeps opened sources open while waiting for the next reply', () => {
    const messages: MyUIMessage[] = [
      userMessage('Прво прашање'),
      {
        id: 'a1',
        metadata: {
          sources: [{ id: 'q1', kind: 'faq', title: FIRST_SOURCE_TITLE }],
        },
        parts: [{ text: 'Завршен одговор', type: 'text' }],
        role: 'assistant',
      },
      {
        id: 'u2',
        metadata: {},
        parts: [{ text: 'Следно прашање', type: 'text' }],
        role: 'user',
      },
    ];

    const view = render(
      <Thread
        messages={messages.slice(0, 2)}
        status="ready"
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: SHOW_SOURCES_LABEL }));
    view.rerender(
      <Thread
        messages={messages}
        status="submitted"
      />,
    );

    expect(
      screen.getByRole('button', { name: HIDE_SOURCES_LABEL }),
    ).toHaveAttribute(ARIA_EXPANDED, 'true');
    expect(screen.getByRole('listitem')).toHaveTextContent(FIRST_SOURCE_TITLE);
  });
});

describe('Thread', () => {
  it('shows the empty state when there are no messages', () => {
    render(
      <Thread
        messages={[]}
        status="ready"
      />,
    );

    expect(screen.getByText('Започни разговор')).toBeInTheDocument();
  });

  it('replaces the empty state with recovery when loading fails', () => {
    // Given an empty selected conversation whose history could not load.
    render(
      <Thread
        activeError={{ code: 'history_load', message: 'request failed' }}
        messages={[]}
        status="error"
      />,
    );

    // When the thread renders the failure, recovery is the primary content.
    expect(screen.getByRole('alert')).toBeVisible();

    // Then welcome content cannot misrepresent the failed conversation as new.
    expect(screen.queryByText('Започни разговор')).not.toBeInTheDocument();
  });

  it('renders a user turn and an assistant answer (last text part)', () => {
    const messages: MyUIMessage[] = [
      userMessage('Кога е роковниот испит?'),
      assistantWithParts([
        { text: 'преамбула', type: 'text' },
        { text: 'Роковниот испит е во јануари.', type: 'text' },
      ]),
    ];
    render(
      <Thread
        messages={messages}
        status="ready"
      />,
    );

    expect(
      screen.getByText(hasText('Кога е роковниот испит?')),
    ).toBeInTheDocument();
    expect(screen.getByTestId(ANSWER_TEXT_TESTID)).toHaveTextContent(
      'Роковниот испит е во јануари.',
    );
    expect(screen.queryByText(hasText('преамбула'))).not.toBeInTheDocument();
  });

  it('renders a persisted error notice after refresh (from message metadata)', () => {
    // After a refresh there is no live activeError; the errored turn is hydrated
    // with metadata.error and must still show the notice, not an empty bubble.
    const messages: MyUIMessage[] = [
      userMessage('прашање'),
      {
        id: 'a1',
        metadata: {
          error: {
            code: 'agent_error',
            message: 'provider secret: persisted detail',
          },
        },
        parts: [],
        role: 'assistant',
      },
    ];
    render(
      <Thread
        messages={messages}
        status="ready"
      />,
    );

    const alert = screen.getByRole('alert');

    expect(alert).toHaveTextContent(
      'Се случи неочекувана грешка. Обиди се повторно.',
    );
    expect(alert).not.toHaveTextContent('provider secret: persisted detail');
  });

  it('prefers the live error over a stale persisted one on the last message', () => {
    const messages: MyUIMessage[] = [
      userMessage('прашање'),
      {
        id: 'a1',
        metadata: {
          error: { code: 'no_answer', message: 'Стара грешка.' },
        },
        parts: [],
        role: 'assistant',
      },
    ];
    render(
      <Thread
        activeError={{ code: 'agent_error', message: 'Грешка во живо.' }}
        messages={messages}
        status="ready"
      />,
    );

    const alert = screen.getByRole('alert');

    expect(alert).toHaveTextContent(
      'Се случи неочекувана грешка. Обиди се повторно.',
    );
    expect(alert).not.toHaveTextContent('Не е пронајден одговор.');
  });

  it('shows the activity line while awaiting the assistant reply', () => {
    render(
      <Thread
        messages={[userMessage('прашање')]}
        status="submitted"
      />,
    );

    expect(screen.getByTestId(ACTIVITY_LINE_TESTID)).toBeInTheDocument();
  });

  it('keeps the activity line mounted when an empty assistant stream shell appears', () => {
    const messages: MyUIMessage[] = [
      userMessage('прашање'),
      assistantWithParts([]),
    ];

    render(
      <Thread
        messages={messages}
        status="streaming"
      />,
    );

    expect(screen.getAllByTestId(ACTIVITY_LINE_TESTID)).toHaveLength(1);
    expect(screen.queryByTestId(ANSWER_TEXT_TESTID)).not.toBeInTheDocument();
  });

  it('does not show elapsed time for a short wait', () => {
    render(
      <Thread
        messages={[userMessage('прашање')]}
        status="submitted"
      />,
    );

    expect(screen.getByTestId(ACTIVITY_LINE_TESTID)).toBeInTheDocument();
    expect(screen.queryByTestId('elapsed')).toBeNull();
  });

  it('passes the active status only to the LAST assistant message while streaming', () => {
    const messages: MyUIMessage[] = [
      userMessage('прашање'),
      assistantWithParts([]),
    ];
    render(
      <Thread
        activeStatus={{ label: SEARCHING }}
        messages={messages}
        status="streaming"
      />,
    );

    expect(screen.getByRole('status')).toHaveTextContent('Пребарување…');
  });

  it('renders per-message actions via renderActions', () => {
    const messages: MyUIMessage[] = [
      assistantWithParts([{ text: 'готово', type: 'text' }]),
    ];
    render(
      <Thread
        messages={messages}
        renderActions={(m) => <span data-testid="acts">{m.id}</span>}
        status="ready"
      />,
    );

    expect(screen.getByTestId('acts')).toHaveTextContent('a1');
  });

  it('keeps completed message actions visible while a later answer streams', () => {
    const messages: MyUIMessage[] = [
      assistantWithParts([{ text: 'готово', type: 'text' }]),
      userMessage('уште едно'),
      { ...assistantWithParts([]), id: 'a2' },
    ];

    render(
      <Thread
        messages={messages}
        renderActions={(m) => <span data-testid="acts">{m.id}</span>}
        status="streaming"
      />,
    );

    expect(screen.getByTestId('acts')).toHaveTextContent('a1');
    expect(screen.getAllByTestId(ACTIVITY_LINE_TESTID)).toHaveLength(1);
  });
});
