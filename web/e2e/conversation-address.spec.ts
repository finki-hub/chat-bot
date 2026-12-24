import { expect, type Page, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';

const FOUR_HOURS_MS = 4 * 60 * 60 * 1_000;
const ADDRESS_A = /\?c=a$/u;
const ADDRESS_B = /\?c=b$/u;
const NEW_ADDRESS = /\/$/u;
const COMPOSER = 'composer-input';
const DRAFT = 'Недовршено';
const TITLES = { a: 'Прв разговор', b: 'Втор разговор' } as const;

const install = async (page: Page): Promise<void> => {
  await page.route('**/api/auth/session', async (route) => {
    await route.fulfill({
      json: {
        expires: '2099-01-01T00:00:00.000Z',
        user: { email: 'student@example.com', name: 'Student' },
      },
    });
  });
  await mockModels(page);
  const entries = Object.entries(TITLES);
  await installMockChatState(page, {
    conversations: entries.map(([id, title]) => ({ id, model: null, title })),
    histories: Object.fromEntries(
      entries.map(([id, title]) => [
        id,
        {
          conversation: { activeStream: null, id, model: null, title },
          messages: [
            {
              id: `${id}-1`,
              parts: [{ text: `Порака од ${title}`, type: 'text' as const }],
              role: 'user' as const,
            },
          ],
        },
      ]),
    ),
    streamUrl: 'http://127.0.0.1:9/stream',
  });
};

const ageLastUse = async (page: Page): Promise<void> => {
  await page.evaluate(
    (usedAt) => {
      localStorage.setItem('finkiHub.lastUsedAt', usedAt);
      sessionStorage.setItem('finkiHub.lastUsedAt', usedAt);
    },
    String(Date.now() - FOUR_HOURS_MS),
  );
};

test('Back and Forward move between conversations, each with its own draft', async ({
  page,
}) => {
  await install(page);
  await page.goto('/?c=a');
  await expect(page.getByText(`Порака од ${TITLES.a}`)).toBeVisible();
  await expect(page).toHaveTitle(`${TITLES.a} · ФИНКИ Хаб / Чат`);
  const composer = page.getByTestId(COMPOSER);
  await composer.fill(DRAFT);

  await page.getByRole('button', { exact: true, name: TITLES.b }).click();
  await expect(page).toHaveURL(ADDRESS_B);
  await expect(page.getByText(`Порака од ${TITLES.b}`)).toBeVisible();
  await expect(composer).toHaveValue('');

  await page.goBack();
  await expect(page).toHaveURL(ADDRESS_A);
  await expect(page.getByText(`Порака од ${TITLES.a}`)).toBeVisible();
  await expect(composer).toHaveValue(DRAFT);

  await page.reload();
  await expect(composer).toHaveValue(DRAFT);
  await expect(page.getByText(`Порака од ${TITLES.a}`)).toBeVisible();

  await page.goForward();
  await expect(page.getByText(`Порака од ${TITLES.b}`)).toBeVisible();
});

test('a visit after a long break starts a new conversation and offers the last one', async ({
  page,
}) => {
  await install(page);
  await page.goto('/?c=a');
  await expect(page.getByText(`Порака од ${TITLES.a}`)).toBeVisible();
  await ageLastUse(page);
  await page.evaluate(() => {
    dispatchEvent(new Event('focus'));
  });

  await expect(page).toHaveURL(NEW_ADDRESS);
  const resume = page.getByRole('button', { name: `Продолжи: ${TITLES.a}` });
  await expect(resume).toBeVisible();
  await resume.click();
  await expect(page).toHaveURL(ADDRESS_A);
  await expect(page.getByText(`Порака од ${TITLES.a}`)).toBeVisible();
});

test('a return to a tab with unsent text keeps its conversation', async ({
  page,
}) => {
  await install(page);
  await page.goto('/?c=a');
  await page.getByTestId(COMPOSER).fill(DRAFT);
  await ageLastUse(page);
  await page.evaluate(() => {
    dispatchEvent(new Event('focus'));
  });

  await expect(page).toHaveURL(ADDRESS_A);
  await expect(page.getByTestId(COMPOSER)).toHaveValue(DRAFT);
});

test('opening an older conversation shows its row in the sidebar', async ({
  page,
}) => {
  await install(page);
  const conversations = Array.from({ length: 60 }, (_, index) => ({
    id: index === 55 ? 'a' : `other-${index}`,
    model: null,
    title: index === 55 ? TITLES.a : `Разговор ${index}`,
  }));
  await page.route('**/api/chat', async (route) => {
    await (route.request().method() === 'GET'
      ? route.fulfill({ json: conversations })
      : route.fallback());
  });

  await page.goto('/?c=a');

  await expect(page.getByTestId('conversation-a')).toBeInViewport();
  await expect(page.getByTestId('conversation-other-0')).not.toBeInViewport();
});
