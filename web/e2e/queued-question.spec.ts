import { expect, type Page, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer, type UiChunk } from './helpers/sse';

const ANSWER_ID = 'txt-queued-answer';
const NEXT = 'А за наредната година?';
const INPUT = 'composer-input';

const FINISHED: UiChunk[] = [
  { delta: ' 200 евра.', id: ANSWER_ID, type: 'text-delta' },
  { id: ANSWER_ID, type: 'text-end' },
  { type: 'finish' },
];

const startAnswer = async (page: Page, tail = FINISHED) => {
  const chatServer = await startChatStreamServer({
    gapMs: 0,
    head: [
      { type: 'start' },
      { id: ANSWER_ID, type: 'text-start' },
      { delta: 'Школарината е', id: ANSWER_ID, type: 'text-delta' },
    ] satisfies UiChunk[],
    holdTail: true,
    tail,
  });
  await mockModels(page);
  await installMockChatState(page, { streamUrl: chatServer.url });
  await page.goto('/');
  await page.getByTestId(INPUT).fill('Колку е школарината?');
  await page.getByTestId('composer-submit').click();
  await expect(page.getByText('Школарината е')).toBeVisible();
  await page.getByTestId(INPUT).fill(NEXT);
  return chatServer;
};

test('sends the next question once the answer is finished', async ({
  page,
}, testInfo) => {
  await page.setViewportSize({ height: 740, width: 375 });
  const chatServer = await startAnswer(page);

  await page.screenshot({ path: testInfo.outputPath('typed.png') });
  await page.getByTestId('composer-queue').click();
  await expect(page.getByTestId('question-queued')).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('queued.png') });
  expect(chatServer.requests).toHaveLength(1);

  chatServer.releaseTail();

  await expect(page.getByTestId(INPUT)).toHaveValue('');
  await expect(page.getByText(NEXT)).toBeVisible();
  await expect.poll(() => chatServer.requests.length).toBe(2);
  expect(chatServer.requests[1]?.body.toString()).toContain(NEXT);
  await chatServer.close();
});

test('keeps it in the box when the answer fails', async ({ page }) => {
  const chatServer = await startAnswer(page, [
    {
      data: { code: 'agent_error', message: 'Грешка.' },
      transient: true,
      type: 'data-error',
    },
    ...FINISHED,
  ]);
  await page.getByTestId(INPUT).press('Enter');
  await expect(page.getByTestId('question-queued')).toBeVisible();

  chatServer.releaseTail();

  await expect(page.getByTestId('question-queued')).toHaveCount(0);
  await expect(page.getByTestId('composer-submit')).toBeEnabled();
  await expect(page.getByTestId(INPUT)).toHaveValue(NEXT);
  expect(chatServer.requests).toHaveLength(1);
  await chatServer.close();
});

test('does not send it after leaving for a new conversation', async ({
  page,
}) => {
  const chatServer = await startAnswer(page);

  await page.getByTestId(INPUT).press('Enter');
  await expect(page.getByTestId('question-queued')).toBeVisible();
  await page.getByRole('button', { name: 'Нов разговор' }).first().click();
  await expect(page.getByText('Школарината е')).toHaveCount(0);

  // A new question is the second request, so the queued one never went out.
  await page.getByTestId(INPUT).fill('Кога е сесијата?');
  await page.getByTestId(INPUT).press('Enter');
  await expect.poll(() => chatServer.requests.length).toBe(2);
  expect(chatServer.requests[1]?.body.toString()).not.toContain(NEXT);
  await chatServer.close();
});
