import { expect, type Page, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer, type UiChunk } from './helpers/sse';

const ANSWER_ID = 'txt-long-answer';
const INPUT = 'composer-input';
const FIRST = 'Кои документи ми требаат?';
const NEXT = 'А колку чини семестар?';
const LAST_LINE = 'Ред 40 од одговорот.';
const ARROW = 'Скролувај до најновата порака';
// The gap above a question at the top.
const REST = 16;
const LINES = Array.from(
  { length: 40 },
  (_, line) => `Ред ${line + 1} од одговорот.`,
);

const text = (delta: string): UiChunk => ({
  delta,
  id: ANSWER_ID,
  type: 'text-delta',
});

const ask = async (page: Page, question: string) => {
  await page.getByTestId(INPUT).fill(question);
  await page.getByTestId('composer-submit').click();
};

// Not over a line: Playwright's hover may scroll to it first.
const wheel = async (page: Page, distance: number) => {
  await page.mouse.move(180, 300);
  await page.mouse.wheel(0, distance);
};

// How far below the top of the thread the question starts.
const questionTop = async (page: Page, question: string): Promise<number> =>
  page
    .getByRole('log')
    .evaluate(
      (log, wanted) =>
        ([...log.querySelectorAll('[data-question]')]
          .find((element) => element.textContent.includes(wanted))
          ?.getBoundingClientRect().top ?? Infinity) -
        log.getBoundingClientRect().top,
      question,
    );

// Lines may end on half a pixel.
const expectQuestionAt = async (page: Page, question: string, top: number) => {
  await expect
    .poll(async () => Math.abs((await questionTop(page, question)) - top))
    .toBeLessThan(2);
};

// The start of the answer is there and its question rests at the top.
const expectAtRest = async (page: Page) => {
  await expect(page.getByText('Ред 20 од одговорот.')).toBeAttached();
  await expectQuestionAt(page, FIRST, REST);
};

// With an id, a finished answer gets its buttons.
const open = async (page: Page, responseId?: string) => {
  const chatServer = await startChatStreamServer({
    gapMs: 0,
    head: [
      { messageMetadata: { responseId }, type: 'start' },
      { id: ANSWER_ID, type: 'text-start' },
      text(LINES.slice(0, 20).join('\n\n')),
    ],
    holdTail: true,
    tail: [
      text(`\n\n${LINES.slice(20).join('\n\n')}`),
      { id: ANSWER_ID, type: 'text-end' },
      { type: 'finish' },
    ],
  });
  await page.setViewportSize({ height: 740, width: 375 });
  await mockModels(page);
  await installMockChatState(page, { streamUrl: chatServer.url });
  await page.goto('/');
  return chatServer;
};

test('a long answer is read from its start', async ({ page }) => {
  const chatServer = await open(page);
  await ask(page, FIRST);

  await expectAtRest(page);
  await expect(page.getByText('Ред 1 од одговорот.')).toBeInViewport();

  chatServer.releaseTail();
  await expect(page.getByText(LAST_LINE)).toBeAttached();
  await expect(page.getByTestId('composer-submit')).toBeVisible();

  await expect(page.getByText('Ред 1 од одговорот.')).toBeInViewport();
  expect(await questionTop(page, FIRST)).toBeGreaterThanOrEqual(0);

  // The arrow leads to the end, and is gone there.
  await page.getByRole('button', { name: ARROW }).click();
  await expect(page.getByText(LAST_LINE)).toBeInViewport();
  await expect(page.getByRole('button', { name: ARROW })).toHaveCount(0);
  await chatServer.close();
});

test('a new question comes to the top wherever the reader was', async ({
  page,
}) => {
  const chatServer = await open(page);
  await ask(page, FIRST);
  await expectAtRest(page);

  // Down to the end and a little back up, as while reading.
  await page.getByRole('button', { name: ARROW }).click();
  chatServer.releaseTail();
  await expect(page.getByText(LAST_LINE)).toBeInViewport();
  await wheel(page, -300);
  await expect(page.getByRole('button', { name: ARROW })).toBeVisible();

  await ask(page, NEXT);

  await expect
    .poll(async () => {
      const top = await questionTop(page, NEXT);
      return top >= 0 && top < 40;
    })
    .toBe(true);
  await chatServer.close();
});

test('a reader who scrolls during an answer is left alone', async ({
  page,
}) => {
  const chatServer = await open(page, 'resp-long');
  await ask(page, FIRST);
  await expectAtRest(page);

  await wheel(page, 200);
  await expectQuestionAt(page, FIRST, REST - 200);
  // The line being read, whatever changes above it.
  const lineTop = () =>
    page
      .getByText('Ред 10 од одговорот.')
      .evaluate((line) => line.getBoundingClientRect().top);
  const before = await lineTop();

  chatServer.releaseTail();
  await expect(page.getByText(LAST_LINE)).toBeAttached();
  await expect(page.getByTestId('answer-actions')).toBeVisible();

  const after = await lineTop();
  expect(Math.abs(after - before)).toBeLessThan(3);
  await chatServer.close();
});

test('a queued question waits below the answer being read', async ({
  page,
}) => {
  const chatServer = await open(page);
  await ask(page, FIRST);
  await expectAtRest(page);
  await page.getByTestId(INPUT).fill(NEXT);
  await page.getByTestId('composer-queue').click();

  chatServer.releaseTail();
  await expect.poll(() => chatServer.requests.length).toBe(2);
  await expect(page.locator('[data-question]')).toHaveCount(2);
  await expect(page.getByText(LAST_LINE)).toHaveCount(2);
  await expectQuestionAt(page, FIRST, REST);

  // The arrow leads to the question first.
  await page.getByRole('button', { name: ARROW }).click();
  await expectQuestionAt(page, NEXT, REST);
  await chatServer.close();
});

test('the arrow keeps following after a small scroll', async ({ page }) => {
  const chatServer = await open(page);
  await ask(page, FIRST);
  await expectAtRest(page);

  await wheel(page, 100);
  await wheel(page, -60);
  await page.getByRole('button', { name: ARROW }).click();
  await expect(page.getByText('Ред 20 од одговорот.')).toBeInViewport();
  await wheel(page, 50);

  chatServer.releaseTail();
  await expect(page.getByText(LAST_LINE)).toBeInViewport();
  await chatServer.close();
});
