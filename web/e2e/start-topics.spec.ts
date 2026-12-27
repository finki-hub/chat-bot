import { expect, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer } from './helpers/sse';

test('the start page topics fit on a phone', async ({ page }) => {
  const server = await startChatStreamServer({ gapMs: 0, head: [], tail: [] });

  try {
    await page.setViewportSize({ height: 844, width: 390 });
    await mockModels(page);
    await installMockChatState(page, { streamUrl: server.url });
    await page.goto('/');

    const topics = page.getByRole('list', { name: 'Или прашај за' });

    await expect(topics).toBeInViewport({ ratio: 1 });
    // The last topic is reached by sliding the row; the page stays put.
    await topics.getByRole('listitem').last().scrollIntoViewIfNeeded();
    await expect(topics.getByRole('listitem').last()).toBeInViewport();
    const overflow = await page.evaluate(
      () =>
        document.documentElement.scrollWidth -
        document.documentElement.clientWidth,
    );
    expect(overflow).toBeLessThanOrEqual(0);
  } finally {
    await server.close();
  }
});
