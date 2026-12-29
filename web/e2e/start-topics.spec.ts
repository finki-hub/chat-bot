import { expect, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer } from './helpers/sse';

test.use({ hasTouch: true, isMobile: true });

test('the start page topics fit on a phone', async ({ page }) => {
  const server = await startChatStreamServer({ gapMs: 0, head: [], tail: [] });

  try {
    await page.setViewportSize({ height: 844, width: 390 });
    await mockModels(page);
    await installMockChatState(page, { streamUrl: server.url });
    await page.goto('/');

    const topics = page.getByRole('list', { name: 'Или прашај за' });

    const input = page.getByTestId('composer-input');

    for (const width of [360, 390, 430]) {
      await page.setViewportSize({ height: 844, width });
      await expect(topics).toBeInViewport({ ratio: 1 });
      expect(
        await topics.evaluate((list) => list.scrollWidth > list.clientWidth),
      ).toBe(false);
    }

    const room = topics.getByRole('button', { name: 'Просторија…' });

    await room.tap();
    // Tapped again after a reload, the restored text still goes on at its end.
    await page.reload();
    await expect(input).toHaveValue('Каде е просторијата ');
    await room.tap();
    await expect(input).toBeFocused();
    await page.keyboard.type('315');
    await expect(input).toHaveValue('Каде е просторијата 315');
    // Another topic keeps the name already typed.
    await topics.getByRole('button', { name: 'Консултации…' }).tap();
    await expect(input).toHaveValue('Кога има консултации 315');
    await expect(topics).toBeVisible();
  } finally {
    await server.close();
  }
});
