import { expect, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';

const SIDEBAR_TOGGLE_LABEL = 'Прикажи/сокриј странична лента';
const STREAM_URL = 'http://127.0.0.1:9/stream';
const CONVERSATION_ID = 'conversation-1';
const CONVERSATION_TITLE = 'Услови за запишување семестар';
const MINIMUM_SHORT_THREAD_HEIGHT = 160;
const VIEWPORT_FIT_COVER_PATTERN = /viewport-fit=cover/u;
const DISCLAIMER_PATTERN = /Не внесувај лични/u;
const LONG_UNBROKEN_TEXT = 'x'.repeat(300);
const LONG_HISTORY = Array.from({ length: 12 }, (_, index) => ({
  id: `message-${index}`,
  parts: [
    {
      text: `Долга тест порака ${index} со доволно текст за прелевање.`,
      type: 'text' as const,
    },
  ],
  role: index % 2 === 0 ? ('user' as const) : ('assistant' as const),
}));

const mockSession = async (page: Parameters<typeof mockModels>[0]) => {
  await page.route('**/api/auth/session', async (route) => {
    await route.fulfill({
      body: JSON.stringify({
        expires: '2099-01-01T00:00:00.000Z',
        user: { email: 'student@example.com', name: 'Student' },
      }),
      contentType: 'application/json',
      status: 200,
    });
  });
};

test('tablet width keeps the chat sidebar in a modal drawer', async ({
  page,
}) => {
  // Given a tablet-width chat shell.
  await page.setViewportSize({ height: 900, width: 768 });
  await page.route('**/api/health', async (route) => {
    await route.fulfill({
      body: JSON.stringify({ ok: true }),
      contentType: 'application/json',
      status: 200,
    });
  });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: CONVERSATION_ID, model: null, title: CONVERSATION_TITLE },
    ],
    streamUrl: STREAM_URL,
  });
  await page.goto('/');

  // When the user opens navigation.
  await expect(page.getByRole('complementary')).toHaveCount(0);
  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();

  // Then navigation overlays the chat instead of permanently narrowing it.
  await expect(
    page.getByRole('dialog', { name: 'Странична лента' }),
  ).toBeVisible();
  await expect(page.locator('#main-content')).toHaveCSS('width', '768px');

  await page
    .getByRole('button', { exact: true, name: CONVERSATION_TITLE })
    .click();

  await expect(
    page.getByRole('dialog', { name: 'Странична лента' }),
  ).toBeHidden();
});

test('narrow fine pointers get a compact row menu', async ({ page }) => {
  // Given a narrow desktop browser with a fine primary pointer.
  await page.setViewportSize({ height: 812, width: 375 });
  await page.route('**/api/health', async (route) => {
    await route.fulfill({
      body: JSON.stringify({ ok: true }),
      contentType: 'application/json',
      status: 200,
    });
  });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: CONVERSATION_ID, model: null, title: CONVERSATION_TITLE },
    ],
    streamUrl: STREAM_URL,
  });
  await page.goto('/');
  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  const row = page.getByTestId(`conversation-${CONVERSATION_ID}`);

  // When the fine pointer hovers the conversation row.
  await row.hover();

  // Then a compact menu trigger appears, sized for a mouse rather than touch.
  const trigger = row.getByRole('button', {
    name: `Дејства за разговорот: ${CONVERSATION_TITLE}`,
  });

  await expect(trigger).toHaveCSS('opacity', '1');
  await expect(trigger).toHaveCSS('width', '28px');
  await trigger.click();
  await expect(
    page.getByRole('menuitem', { name: 'Преименувај' }),
  ).toBeVisible();
});

test('short mobile viewports preserve a readable message region', async ({
  page,
}) => {
  // Given a keyboard-height viewport with an active conversation.
  await page.setViewportSize({ height: 430, width: 320 });
  await page.route('**/api/health', async (route) => {
    await route.fulfill({
      body: JSON.stringify({ ok: true }),
      contentType: 'application/json',
      status: 200,
    });
  });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: CONVERSATION_ID, model: null, title: CONVERSATION_TITLE },
    ],
    histories: {
      [CONVERSATION_ID]: {
        conversation: {
          activeStream: null,
          id: CONVERSATION_ID,
          model: null,
          title: CONVERSATION_TITLE,
        },
        messages: LONG_HISTORY,
      },
    },
    streamUrl: STREAM_URL,
  });
  await page.goto('/');
  await expect(page.locator('meta[name="viewport"]')).toHaveAttribute(
    'content',
    VIEWPORT_FIT_COVER_PATTERN,
  );
  await expect(
    page.getByRole('log').getByRole('img', { name: 'ФИНКИ Хаб' }),
  ).toBeInViewport({ ratio: 1 });
  await expect(
    page.getByRole('button', { name: 'Скролувај до најновата порака' }),
  ).toHaveCount(0);
  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  await page
    .getByRole('button', { exact: true, name: CONVERSATION_TITLE })
    .click();
  await expect(
    page.getByText('Долга тест порака 11 со доволно текст за прелевање.'),
  ).toBeAttached();

  // When the fixed shell settles, the conversation remains practically usable.
  const thread = await page.getByRole('log').boundingBox();
  const contextBar = page.getByTestId('chat-context-bar');
  const disclaimer = page.getByText(DISCLAIMER_PATTERN);

  // Then fixed chrome leaves enough height to read more than one message line.
  expect(thread).not.toBeNull();
  if (thread === null) {
    throw new TypeError('Expected the conversation thread to be visible');
  }
  expect(thread.height).toBeGreaterThanOrEqual(MINIMUM_SHORT_THREAD_HEIGHT);
  // The header carries the title and share control, so there is no second bar,
  // and the privacy notice stays on the new-chat screen.
  await expect(contextBar).toBeHidden();
  await expect(page.getByTestId('header-conversation-title')).toHaveText(
    CONVERSATION_TITLE,
  );
  await expect(
    page
      .getByRole('banner')
      .getByRole('button', { name: 'Дејства за разговорот' }),
  ).toBeVisible();
  await expect(disclaimer).toBeHidden();
  await expect
    .poll(async () =>
      page
        .getByRole('log')
        .locator(':scope > div')
        .first()
        .evaluate(
          (element) =>
            element.scrollHeight - element.clientHeight - element.scrollTop,
        ),
    )
    .toBeLessThanOrEqual(1);
});

test('narrow message bubbles wrap unbroken user and assistant content', async ({
  page,
}) => {
  // Given a narrow conversation containing unbroken content from both roles.
  await page.setViewportSize({ height: 568, width: 320 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: CONVERSATION_ID, model: null, title: CONVERSATION_TITLE },
    ],
    histories: {
      [CONVERSATION_ID]: {
        conversation: {
          activeStream: null,
          id: CONVERSATION_ID,
          model: null,
          title: CONVERSATION_TITLE,
        },
        messages: [
          {
            id: 'long-user-message',
            parts: [{ text: LONG_UNBROKEN_TEXT, type: 'text' }],
            role: 'user',
          },
          {
            id: 'long-assistant-message',
            parts: [{ text: LONG_UNBROKEN_TEXT, type: 'text' }],
            role: 'assistant',
          },
        ],
      },
    },
    streamUrl: STREAM_URL,
  });
  await page.goto('/');
  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  await page
    .getByRole('button', { exact: true, name: CONVERSATION_TITLE })
    .click();

  const messageText = page.getByText(LONG_UNBROKEN_TEXT, { exact: true });
  await expect(messageText).toHaveCount(2);
  const renderedMessages = await messageText.all();

  // Then neither rendered message clips or expands beyond its available width.
  for (const text of renderedMessages) {
    const metrics = await text.evaluate((element) => ({
      clientWidth: element.clientWidth,
      overflowWrap: getComputedStyle(element).overflowWrap,
      scrollWidth: element.scrollWidth,
    }));
    expect(metrics.overflowWrap).toBe('anywhere');
    expect(metrics.scrollWidth).toBeLessThanOrEqual(metrics.clientWidth);
  }
});

test('a phone on its side leaves most of the screen to the messages', async ({
  page,
}) => {
  await page.setViewportSize({ height: 360, width: 740 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: CONVERSATION_ID, model: null, title: CONVERSATION_TITLE },
    ],
    histories: {
      [CONVERSATION_ID]: {
        conversation: {
          activeStream: null,
          id: CONVERSATION_ID,
          model: null,
          title: CONVERSATION_TITLE,
        },
        messages: LONG_HISTORY,
      },
    },
    streamUrl: STREAM_URL,
  });
  await page.goto(`/?c=${CONVERSATION_ID}`);
  await expect(page.getByTestId('header-conversation-title')).toHaveText(
    CONVERSATION_TITLE,
  );
  await expect(page.getByTestId('chat-context-bar')).toBeHidden();

  // The only way to change the theme.
  await expect(
    page.getByRole('banner').getByRole('button', { name: 'Промени тема' }),
  ).toBeVisible();

  const thread = await page.getByRole('log').boundingBox();

  expect(thread?.height).toBeGreaterThanOrEqual(230);

  // The text field and the send button share one row.
  const input = await page.getByTestId('composer-input').boundingBox();
  const submit = await page.getByTestId('composer-submit').boundingBox();

  expect(input?.width).toBeGreaterThanOrEqual(200);
  expect(submit?.y).toBeLessThan((input?.y ?? 0) + (input?.height ?? 0));

  // The notice about a too long question gets a row of its own.
  await page.getByTestId('composer-input').fill('а '.repeat(2_100));
  const notice = await page.getByText('/4000').boundingBox();
  const filled = await page.getByTestId('composer-input').boundingBox();

  expect((notice?.y ?? 0) + (notice?.height ?? 0)).toBeLessThanOrEqual(
    filled?.y ?? 0,
  );
});

test('long conversation names take two lines and do not move on hover', async ({
  page,
}) => {
  await page.setViewportSize({ height: 800, width: 1_366 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      {
        id: CONVERSATION_ID,
        model: null,
        title: 'Распоред на часови кај Костадин Мишев',
      },
    ],
    streamUrl: STREAM_URL,
  });
  await page.goto('/');
  const row = page.getByTestId(`conversation-${CONVERSATION_ID}`);
  const name = row.getByText('Костадин Мишев');
  await expect(name).toBeVisible();
  const fits = await name.evaluate(
    (element) => element.scrollHeight <= element.clientHeight,
  );
  const before = await row.boundingBox();
  await row.hover();

  expect(fits).toBe(true);
  expect(before?.height).toBeGreaterThan(40);
  expect(await row.boundingBox()).toStrictEqual(before);
});
