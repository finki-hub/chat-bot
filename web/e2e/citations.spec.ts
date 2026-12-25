import { expect, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer } from './helpers/sse';

const FILLER = Array.from(
  { length: 40 },
  (_, index) => `Пасус ${String(index)}.`,
).join('\n\n');

test('goes from a citation to its preview and on to its card', async ({
  page,
}) => {
  const server = await startChatStreamServer({
    gapMs: 0,
    head: [
      { type: 'start' },
      { id: 'a', type: 'text-start' },
      {
        delta: `Чини 3.000 денари [1].\n\n${FILLER}`,
        id: 'a',
        type: 'text-delta',
      },
      { id: 'a', type: 'text-end' },
      {
        messageMetadata: {
          responseId: '99999999-8888-7777-6666-555555555555',
          sources: [
            {
              id: 'q1',
              kind: 'faq',
              ref: 1,
              snippet: 'Приложи доказ за уплата.',
              title: 'Испишување',
            },
          ],
        },
        type: 'message-metadata',
      },
      { type: 'finish' },
    ],
    tail: [],
  });

  try {
    await page.route('**/api/health', async (route) => {
      await route.fulfill({ body: '{}', contentType: 'application/json' });
    });
    await mockModels(page);
    await installMockChatState(page, { streamUrl: server.url });
    await page.goto('/');
    await page.getByTestId('composer-input').fill('Колку чини испишување?');
    await page.getByTestId('composer-input').press('Enter');

    const chip = page.getByTestId('citation');
    await chip.click();
    const preview = page.getByRole('dialog', { name: 'Извор 1' });
    await expect(preview).toContainText('Приложи доказ за уплата.');

    await preview
      .getByRole('button', { name: 'Прикажи ги сите извори' })
      .click();
    await expect(chip).toBeFocused();
    await expect(chip).not.toBeInViewport();
    await expect(
      page.getByTestId('source-panel').getByText('Испишување'),
    ).toBeInViewport();
  } finally {
    await server.close();
  }
});
