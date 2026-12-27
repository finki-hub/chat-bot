import { expect, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';

test('Dark Reader is locked out only of the dark theme', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await mockModels(page);
  await installMockChatState(page, { streamUrl: 'http://127.0.0.1:1' });
  await page.goto('/');

  const lock = page.locator('meta[name="darkreader-lock"]');
  const toggle = page.getByRole('button', { name: 'Промени тема' });

  await expect(toggle).toBeVisible();
  await expect(lock).toHaveCount(1);
  await toggle.click();
  await expect(lock).toHaveCount(0);
  await toggle.click();
  await expect(lock).toHaveCount(1);
});
