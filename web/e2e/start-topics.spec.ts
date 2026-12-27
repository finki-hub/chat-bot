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

    await expect(topics).toBeInViewport({ ratio: 1 });
    expect(
      await topics.evaluate((list) => list.scrollWidth > list.clientWidth),
    ).toBe(true);
    // A topic cut off at the edge shows that the row slides.
    for (const width of [360, 390, 430]) {
      await page.setViewportSize({ height: 844, width });
      expect(
        await topics.evaluate((list) => {
          const edge = list.getBoundingClientRect().right;

          return [...list.children].some((item) => {
            const { left, right } = item.getBoundingClientRect();
            return left < edge - 24 && right > edge + 8;
          });
        }),
      ).toBe(true);
    }
    // The last topic is reached by sliding the row; the page stays put.
    await topics.getByRole('listitem').last().scrollIntoViewIfNeeded();
    await expect(topics.getByRole('listitem').last()).toBeInViewport();
    const overflowing = await topics.evaluate((list) => {
      let parent = list.parentElement;

      while (parent !== null) {
        if (parent.scrollWidth > parent.clientWidth) return true;
        parent = parent.parentElement;
      }

      return false;
    });
    expect(overflowing).toBe(false);
  } finally {
    await server.close();
  }
});
