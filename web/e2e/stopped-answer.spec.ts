import { expect, type Page, test } from '@playwright/test';

import type { MyUIMessage } from '@/lib/api-types';
import type { ChatConversationHistory } from '@/lib/conversation-types';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer, type UiChunk } from './helpers/sse';

const CONVERSATION_ID = '33333333-4444-4555-8666-777777777777';
const MODEL = 'claude-sonnet-5-6';
const TITLE = 'Запрен одговор';
const ANSWER_ID = 'assistant-first';
const OLD_ANSWER = 'Стар одговор';
const NOTICE = 'Одговорот не е завршен.';

const history: ChatConversationHistory = {
  conversation: {
    activeStream: null,
    id: CONVERSATION_ID,
    model: MODEL,
    title: TITLE,
  },
  messages: [
    {
      id: 'user-first',
      metadata: {},
      parts: [{ text: 'Прашање', type: 'text' }],
      role: 'user',
    },
    {
      id: ANSWER_ID,
      metadata: { inferenceModel: MODEL, responseId: 'response-old' },
      parts: [{ text: OLD_ANSWER, type: 'text' }],
      role: 'assistant',
    } satisfies MyUIMessage,
  ],
};

// A stream that starts an answer and then sends nothing before the stop.
const startOnly = (replacementMessageId?: string): UiChunk[] => [
  {
    messageId: replacementMessageId ?? 'assistant-new',
    messageMetadata: {
      inferenceModel: MODEL,
      responseId: '44444444-5555-4666-8777-888888888888',
      ...(replacementMessageId !== undefined && { replacementMessageId }),
    },
    type: 'start',
  },
];

const openConversation = async (page: Page, streamUrl: string) => {
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [{ id: CONVERSATION_ID, model: MODEL, title: TITLE }],
    histories: { [CONVERSATION_ID]: history },
    streamUrl,
  });
  await page.goto('/');
  await page.getByRole('button', { exact: true, name: TITLE }).click();
  await expect(page.getByText(OLD_ANSWER)).toBeVisible();
};

test('stopping a new answer before any text offers a retry', async ({
  page,
}) => {
  const server = await startChatStreamServer({
    gapMs: 30_000,
    head: startOnly(),
    tail: [],
  });

  try {
    await openConversation(page, server.url);
    await page.getByRole('textbox', { name: 'Порака' }).fill('Ново прашање');
    await page.getByRole('button', { name: 'Испрати' }).click();
    await page.getByRole('button', { name: 'Запри' }).click();

    await expect(page.getByText(NOTICE)).toBeVisible();
    const retryRequest = page.waitForRequest(
      (request) =>
        request.url().endsWith('/api/chat') && request.method() === 'POST',
    );
    await page.getByRole('button', { name: 'Обиди се повторно' }).click();
    const sent = await retryRequest;
    const body = sent.postDataJSON() as {
      messages: MyUIMessage[];
    };

    expect(body.messages.at(-1)?.parts).toStrictEqual([
      { text: 'Ново прашање', type: 'text' },
    ]);
  } finally {
    await server.close();
  }
});

test('double-clicking send does not stop the answer', async ({ page }) => {
  const server = await startChatStreamServer({
    gapMs: 30_000,
    head: startOnly(),
    tail: [],
  });

  try {
    await openConversation(page, server.url);
    await page.getByRole('textbox', { name: 'Порака' }).fill('Ново прашање');
    await page.getByRole('button', { name: 'Испрати' }).hover();
    await page.mouse.down();
    await page.mouse.up();
    await expect(page.getByRole('button', { name: 'Запри' })).toBeVisible();
    await page.mouse.down({ clickCount: 2 });
    await page.mouse.up({ clickCount: 2 });

    await expect(page.getByText(NOTICE)).toBeHidden();

    // Still answering, so a separate click stops it.
    await page.getByRole('button', { name: 'Запри' }).click();

    await expect(page.getByText(NOTICE)).toBeVisible();
  } finally {
    await server.close();
  }
});

test('stopping a regeneration before any text keeps the old answer', async ({
  page,
}) => {
  const server = await startChatStreamServer({
    gapMs: 30_000,
    head: startOnly(ANSWER_ID),
    tail: [],
  });

  try {
    await openConversation(page, server.url);
    await page.getByRole('button', { name: 'Регенерирај' }).click();
    await page.getByRole('button', { name: 'Запри' }).click();

    await expect(page.getByText(OLD_ANSWER)).toBeVisible();
    await expect(page.getByText(NOTICE)).toHaveCount(0);
  } finally {
    await server.close();
  }
});
