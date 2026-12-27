import { expect, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';

const CONVERSATION_ID = '11111111-1111-4111-8111-111111111111';
const STREAM_URL = 'http://127.0.0.1:9/stream';

test.use({ hasTouch: true, isMobile: true });

test('text fields stay large enough that a phone on its side does not zoom in', async ({
  page,
}) => {
  await page.setViewportSize({ height: 390, width: 844 });
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');

  await expect(page.getByTestId('composer-input')).toHaveCSS(
    'font-size',
    '16px',
  );
});

test('the mentor list stays on the screen of a phone on its side', async ({
  page,
}) => {
  await page.setViewportSize({ height: 360, width: 740 });
  await page.route('**/api/professors', async (route) => {
    await route.fulfill({
      body: JSON.stringify(
        Array.from({ length: 30 }, (_, index) => ({
          cabinet: null,
          consultations: null,
          id: index,
          // eslint-disable-next-line camelcase -- mirrors the API wire contract.
          mentor_eligible: true,
          name: `Професор ${String(index)}`,
          position: 'Редовен професор',
          profile: null,
          title: 'д-р',
        })),
      ),
      contentType: 'application/json',
      status: 200,
    });
  });
  await page.goto('/committee');

  const select = page.getByTestId('committee-mentor-select');
  // A tap before the page is ready does nothing.
  await expect(async () => {
    await page.getByText('Имам договорено ментор').click();
    await expect(select).toBeVisible({ timeout: 500 });
  }).toPass();
  await select.click();

  const search = page.getByPlaceholder('Пребарај по име или звање…');
  // Its frame trims a little of the empty space around the text.
  await expect(search).toBeInViewport({ ratio: 0.9 });
  await expect(search).toHaveCSS('font-size', '16px');
  await expect(
    page.getByRole('option', { name: 'Професор 0' }),
  ).toBeInViewport();
});

test('answers follow a larger text size', async ({ page }) => {
  const conversation = {
    activeStream: null,
    id: CONVERSATION_ID,
    model: null,
    title: 'Испити',
  };

  await page.setViewportSize({ height: 844, width: 390 });
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [conversation],
    histories: {
      [CONVERSATION_ID]: {
        conversation,
        messages: [
          {
            id: 'a1',
            metadata: {},
            parts: [{ text: 'Одговор.', type: 'text' }],
            role: 'assistant',
          },
        ],
      },
    },
    streamUrl: STREAM_URL,
  });
  await page.goto(`/?c=${CONVERSATION_ID}`);

  const text = page.getByTestId('answer-text').getByText('Одговор.');
  await expect(text).toHaveCSS('font-size', '15px');
  await page.addStyleTag({ content: 'html { font-size: 20px }' });
  await expect(text).toHaveCSS('font-size', '18.75px');
});
