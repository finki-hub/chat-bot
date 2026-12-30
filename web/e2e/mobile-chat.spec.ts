import { expect, type Locator, type Page, test } from '@playwright/test';

import type { ModelCatalog } from '@/lib/api-types';

/* eslint-disable camelcase -- catalog fixtures mirror the API wire contract. */
import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';

// A layout check needs the element on screen, so a missing box fails the test.
const boxOf = async (locator: Locator) => {
  const box = await locator.boundingBox();
  if (box === null) {
    throw new Error('Element has no bounding box');
  }
  return box;
};

const bottomOf = (box: { height: number; y: number }): number =>
  box.y + box.height;

type MockSessionUser = {
  readonly email?: string;
  readonly name?: string;
};

const DEFAULT_SESSION_USER = {
  email: 'student@example.com',
  name: 'Student',
} as const satisfies MockSessionUser;
const CONVERSATION_TITLE = 'Услови за запишување семестар';
const SIDEBAR_TOGGLE_LABEL = 'Прикажи/сокриј странична лента';
const SIDEBAR_DIALOG_LABEL = 'Странична лента';
const CREDENTIALS_LABEL = 'API клучеви';
const ACCOUNT_MENU_LABEL = 'Корисничко мени: Student, student@example.com';
const CREDENTIAL_DIALOG_LABEL = 'Лични API клучеви';
const SAVE_CREDENTIALS_LABEL = 'Зачувај клучеви';
const CREDENTIAL_FORM_REGION_SELECTOR = 'form > div';
const EMPTY_JSON = '{}';
const CONVERSATION_ID = '11111111-1111-4111-8111-111111111111';
const STREAM_URL = 'http://127.0.0.1:9/stream';
const SPONSORED_MODEL = 'gpt-6-luna';
const SPONSORED_CATALOG: ModelCatalog = {
  models: [
    {
      availability: 'sponsored',
      id: SPONSORED_MODEL,
      name: 'GPT-6 Luna',
      provider: 'openai',
      sponsored_quota: {
        limit: 5,
        remaining: 3,
        resets_at: '2099-01-01T12:00:00Z',
      },
    },
  ],
  source: 'live',
  version: 1,
};
const mockSession = async (
  page: Page,
  user: MockSessionUser = DEFAULT_SESSION_USER,
): Promise<void> => {
  await page.route('**/api/health', async (route) => {
    await route.fulfill({
      body: JSON.stringify({ ok: true }),
      contentType: 'application/json',
      status: 200,
    });
  });
  await page.route('**/api/auth/session', async (route) => {
    await route.fulfill({
      body: JSON.stringify({
        expires: '2099-01-01T00:00:00.000Z',
        user,
      }),
      contentType: 'application/json',
      status: 200,
    });
  });
};

test('mobile drawer traps focus, closes with Escape, and restores the trigger', async ({
  page,
}) => {
  await page.setViewportSize({ height: 812, width: 375 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');

  const trigger = page.getByRole('button', {
    name: SIDEBAR_TOGGLE_LABEL,
  });
  await trigger.click();

  const drawer = page.getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL });
  await expect(drawer).toBeVisible();
  await expect(
    drawer.getByRole('button', { name: 'Нов разговор' }),
  ).toBeFocused();

  await page.keyboard.press('Shift+Tab');
  await expect(drawer).toContainText('Нов разговор');

  await page.keyboard.press('Escape');
  await expect(drawer).toBeHidden();
  await expect(trigger).toBeFocused();
});

test('mobile primary controls meet the 44px touch target minimum', async ({
  page,
}) => {
  await page.setViewportSize({ height: 812, width: 375 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');
  await expect(page.getByTestId('composer-submit')).toBeVisible();

  const controls = [
    page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }),
    page.getByRole('button', { name: 'Промени тема' }),
    page.getByTestId('composer-submit'),
  ];

  for (const control of controls) {
    const box = await control.boundingBox();
    expect(box?.height).toBeGreaterThanOrEqual(44);
    expect(box?.width).toBeGreaterThanOrEqual(44);
  }

  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  const drawer = page.getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL });
  const accountTrigger = drawer.getByRole('button', {
    name: ACCOUNT_MENU_LABEL,
  });
  const triggerBox = await accountTrigger.boundingBox();

  expect(triggerBox?.height).toBeGreaterThanOrEqual(44);
  expect(triggerBox?.width).toBeGreaterThanOrEqual(44);
});

test('mobile conversation actions use one touch-friendly overflow menu', async ({
  page,
}) => {
  // Given a conversation in the compact sidebar.
  await page.setViewportSize({ height: 812, width: 375 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: 'conversation-1', model: null, title: CONVERSATION_TITLE },
    ],
    streamUrl: STREAM_URL,
  });
  await page.goto('/');
  const sidebarToggle = page.getByRole('button', {
    name: SIDEBAR_TOGGLE_LABEL,
  });
  await sidebarToggle.click();
  const drawer = page.getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL });

  // When the row action trigger is opened.
  const actionsTrigger = drawer.getByRole('button', {
    name: `Дејства за разговорот: ${CONVERSATION_TITLE}`,
  });
  const triggerBox = await actionsTrigger.boundingBox();
  await actionsTrigger.click();

  // Then one 44px trigger exposes labeled menu actions without crowding the title.
  expect(triggerBox?.height).toBeGreaterThanOrEqual(44);
  expect(triggerBox?.width).toBeGreaterThanOrEqual(44);
  await expect(
    page.getByRole('menuitem', { name: 'Генерирај име' }),
  ).toBeVisible();
  await expect(
    page.getByRole('menuitem', { name: 'Преименувај' }),
  ).toBeVisible();
  await expect(page.getByRole('menuitem', { name: 'Избриши' })).toBeVisible();
});

test('mobile keeps account actions in the profile menu and opens credentials after closing the drawer', async ({
  page,
}) => {
  await page.setViewportSize({ height: 812, width: 375 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');

  const sidebarToggle = page.getByRole('button', {
    name: SIDEBAR_TOGGLE_LABEL,
  });
  await sidebarToggle.click();
  const drawer = page.getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL });
  const accountTrigger = drawer.getByRole('button', {
    name: ACCOUNT_MENU_LABEL,
  });

  await expect(accountTrigger).toContainText('Student');
  await expect(accountTrigger).toContainText('student@example.com');
  await accountTrigger.click();
  await expect(page.getByRole('menuitem', { name: 'Одјави се' })).toBeVisible();
  await page.getByRole('menuitem', { name: CREDENTIALS_LABEL }).click();

  await expect(drawer).toBeHidden();
  const credentialsDialog = page.getByRole('dialog', {
    name: 'Лични API клучеви',
  });
  await expect(credentialsDialog).toBeVisible();
  await expect(
    page.getByRole('button', { name: CREDENTIALS_LABEL }),
  ).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Одјави се' })).toHaveCount(0);
  await page.keyboard.press('Escape');
  await expect(sidebarToggle).toBeFocused();
});

test('credential actions follow their visual order while the provider list alone scrolls', async ({
  page,
}) => {
  await page.setViewportSize({ height: 560, width: 375 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');

  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  await page
    .getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL })
    .getByRole('button', {
      name: ACCOUNT_MENU_LABEL,
    })
    .click();
  await page.getByRole('menuitem', { name: CREDENTIALS_LABEL }).click();

  const dialog = page.getByRole('dialog', { name: CREDENTIAL_DIALOG_LABEL });
  const cancel = dialog.getByRole('button', { name: 'Откажи' });
  const save = dialog.getByRole('button', { name: SAVE_CREDENTIALS_LABEL });
  // The dialog moves while it opens, which would spoil the positions below.
  await dialog.evaluate(async (element) => {
    await Promise.all(
      element.getAnimations().map((animation) => animation.finished),
    );
  });
  await dialog.getByLabel('OpenAI API клуч').fill('sk-order-test');
  const cancelBox = await cancel.boundingBox();
  const saveBox = await save.boundingBox();
  expect(cancelBox?.y).toBeLessThan(saveBox?.y ?? 0);
  await cancel.focus();
  await page.keyboard.press('Tab');
  await expect(save).toBeFocused();

  const dialogBox = await dialog.boundingBox();
  expect(dialogBox?.y).toBeGreaterThanOrEqual(0);
  expect(
    (dialogBox?.y ?? 0) + (dialogBox?.height ?? Infinity),
  ).toBeLessThanOrEqual(560);
  const scroller = dialog.locator(CREDENTIAL_FORM_REGION_SELECTOR).first();
  await expect
    .poll(() =>
      scroller.evaluate(
        (element) => element.scrollHeight > element.clientHeight,
      ),
    )
    .toBe(true);
  const footerBox = await dialog
    .locator('[data-slot="dialog-footer"]')
    .boundingBox();
  const footerY = footerBox?.y;
  await scroller.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  const scrolledFooterBox = await dialog
    .locator('[data-slot="dialog-footer"]')
    .boundingBox();
  const scrolledFooterY = scrolledFooterBox?.y;
  expect(Math.abs((scrolledFooterY ?? Infinity) - (footerY ?? 0))).toBeLessThan(
    1,
  );
});

test('credential save errors stay attributed and visible at responsive heights', async ({
  page,
}) => {
  await page.setViewportSize({ height: 640, width: 375 });
  await mockSession(page);
  await mockModels(page, []);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.route('**/api/chat/credentials', async (route) => {
    if (route.request().method() === 'PUT') {
      await route.fulfill({
        body: EMPTY_JSON,
        contentType: 'application/json',
        status: 422,
      });
      return;
    }
    await route.fallback();
  });
  await page.goto('/');
  await page.addStyleTag({
    content: 'nextjs-portal { display: none !important; }',
  });

  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  await page
    .getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL })
    .getByRole('button', {
      name: ACCOUNT_MENU_LABEL,
    })
    .click();
  await page.getByRole('menuitem', { name: CREDENTIALS_LABEL }).click();

  const dialog = page.getByRole('dialog', { name: CREDENTIAL_DIALOG_LABEL });
  const openaiBaseUrl = dialog.getByLabel('OpenAI Base URL (опционално)');
  await dialog.getByLabel('OpenAI API клуч').fill('sk-visual-test');
  await dialog
    .locator('section', {
      has: page.getByRole('heading', { exact: true, name: 'OpenAI' }),
    })
    .getByText('Напредно: сопствен endpoint')
    .click();
  await openaiBaseUrl.fill('https://blocked.example/v1');
  await dialog.getByRole('button', { name: SAVE_CREDENTIALS_LABEL }).click();

  await expect(openaiBaseUrl).toHaveAttribute('aria-invalid', 'true');
  await expect(dialog.getByRole('alert')).toContainText('OpenAI');
  await expect(dialog.getByRole('alert')).toContainText(
    'Base URL адресата не е дозволена.',
  );

  for (const viewport of [
    { height: 640, label: 'mobile-constrained-640', width: 375 },
    { height: 900, label: 'tablet', width: 768 },
    { height: 800, label: 'desktop', width: 1_280 },
  ] as const) {
    await page.setViewportSize(viewport);
    const alert = dialog.getByRole('alert');
    await expect(alert).toBeVisible();
    await expect(alert).toHaveCSS('text-wrap', 'pretty');
    await expect(dialog).toHaveCSS('overflow', 'clip');
    expect(
      await alert.evaluate((element) =>
        element.textContent.includes('за\u{00A0}стандардниот\u{00A0}endpoint'),
      ),
    ).toBe(true);
    expect(
      await dialog.evaluate((element) => {
        element.scrollTop = 100;
        return element.scrollTop;
      }),
    ).toBe(0);
    if (viewport.label === 'mobile-constrained-640') {
      await test.step('keeps the scroll body separate from fixed actions', async () => {
        const dialogBox = await boxOf(dialog);
        const alertBox = await boxOf(alert);
        const scroller = dialog
          .locator(CREDENTIAL_FORM_REGION_SELECTOR)
          .first();
        const actionArea = dialog
          .locator(CREDENTIAL_FORM_REGION_SELECTOR)
          .last();
        const scrollerBox = await boxOf(scroller);
        const actionAreaBox = await boxOf(actionArea);
        const saveBox = await boxOf(
          dialog.getByRole('button', { name: SAVE_CREDENTIALS_LABEL }),
        );
        expect(dialogBox.y).toBeGreaterThanOrEqual(0);
        expect(bottomOf(dialogBox)).toBeLessThanOrEqual(viewport.height);
        expect(bottomOf(scrollerBox)).toBeLessThanOrEqual(actionAreaBox.y);
        expect(alertBox.y).toBeGreaterThanOrEqual(actionAreaBox.y);
        expect(alertBox.y).toBeGreaterThanOrEqual(dialogBox.y);
        expect(scrollerBox.height).toBeGreaterThan(0);
        expect(bottomOf(alertBox)).toBeLessThan(saveBox.y);
        expect(bottomOf(saveBox)).toBeLessThanOrEqual(viewport.height);
      });
    }
  }
});

test('short credential error states keep both actions inside the dialog', async ({
  page,
}) => {
  await page.setViewportSize({ height: 320, width: 375 });
  await mockSession(page);
  await mockModels(page, []);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.route('**/api/chat/credentials', async (route) => {
    if (route.request().method() === 'PUT') {
      await route.fulfill({
        body: EMPTY_JSON,
        contentType: 'application/json',
        status: 422,
      });
      return;
    }
    await route.fallback();
  });
  await page.goto('/');

  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  await page
    .getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL })
    .getByRole('button', { name: ACCOUNT_MENU_LABEL })
    .click();
  await page.getByRole('menuitem', { name: CREDENTIALS_LABEL }).click();

  const dialog = page.getByRole('dialog', { name: CREDENTIAL_DIALOG_LABEL });
  await dialog.getByLabel('OpenAI API клуч').fill('sk-short-height');
  await dialog
    .locator('section', {
      has: page.getByRole('heading', { exact: true, name: 'OpenAI' }),
    })
    .getByText('Напредно: сопствен endpoint')
    .click();
  await dialog
    .getByLabel('OpenAI Base URL (опционално)')
    .fill('https://blocked.example/v1');
  await dialog.getByRole('button', { name: SAVE_CREDENTIALS_LABEL }).click();

  const alert = dialog.getByRole('alert');
  const scroller = dialog.locator(CREDENTIAL_FORM_REGION_SELECTOR).first();
  const actionArea = dialog.locator(CREDENTIAL_FORM_REGION_SELECTOR).last();
  const cancel = dialog.getByRole('button', { name: 'Откажи' });
  const save = dialog.getByRole('button', { name: SAVE_CREDENTIALS_LABEL });
  await expect(alert).toBeVisible();
  await expect
    .poll(() => scroller.evaluate((element) => element.scrollTop))
    .toBe(0);
  await expect
    .poll(() =>
      scroller.evaluate(
        (element) => element.scrollHeight > element.clientHeight,
      ),
    )
    .toBe(true);

  const dialogBox = await boxOf(dialog);
  const scrollerBox = await boxOf(scroller);
  const actionAreaBox = await boxOf(actionArea);
  const alertBox = await boxOf(alert);
  const cancelBox = await boxOf(cancel);
  const saveBox = await boxOf(save);
  const dialogBottom = bottomOf(dialogBox);

  expect(alertBox.y).toBeGreaterThanOrEqual(scrollerBox.y);
  expect(bottomOf(scrollerBox)).toBeLessThanOrEqual(actionAreaBox.y);
  expect(bottomOf(cancelBox)).toBeLessThanOrEqual(dialogBottom);
  expect(bottomOf(saveBox)).toBeLessThanOrEqual(dialogBottom);
});

test('all provider failures keep credential actions inside a constrained viewport', async ({
  page,
}) => {
  await page.setViewportSize({ height: 560, width: 375 });
  await mockSession(page);
  await mockModels(page, []);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.route('**/api/chat/credentials', async (route) => {
    if (route.request().method() === 'PUT') {
      await route.fulfill({
        body: EMPTY_JSON,
        contentType: 'application/json',
        status: 422,
      });
      return;
    }
    await route.fallback();
  });
  await page.goto('/');

  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  await page
    .getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL })
    .getByRole('button', { name: ACCOUNT_MENU_LABEL })
    .click();
  await page.getByRole('menuitem', { name: CREDENTIALS_LABEL }).click();

  const dialog = page.getByRole('dialog', { name: CREDENTIAL_DIALOG_LABEL });
  for (const provider of [
    'OpenAI',
    'Google / Gemini',
    'Anthropic',
    'Ollama',
  ] as const) {
    await dialog.getByLabel(`${provider} API клуч`).fill('sk-failure-test');
    await dialog
      .locator('section', {
        has: page.getByRole('heading', { exact: true, name: provider }),
      })
      .getByText('Напредно: сопствен endpoint')
      .click();
    await dialog
      .getByLabel(`${provider} Base URL (опционално)`)
      .fill('https://blocked.example/v1');
  }
  await dialog.getByRole('button', { name: SAVE_CREDENTIALS_LABEL }).click();

  const alert = dialog.getByRole('alert');
  const save = dialog.getByRole('button', { name: SAVE_CREDENTIALS_LABEL });
  await expect(alert).toBeVisible();
  await expect(alert).toContainText('OpenAI');
  await expect(alert).toContainText('Ollama');
  const dialogBox = await dialog.boundingBox();
  const alertBox = await alert.boundingBox();
  const saveBox = await save.boundingBox();

  expect(alertBox?.y).toBeGreaterThanOrEqual(dialogBox?.y ?? 0);
  expect((saveBox?.y ?? Infinity) + (saveBox?.height ?? 0)).toBeLessThanOrEqual(
    560,
  );
});

test('credential dialog falls back to the persistent header trigger after a desktop-to-mobile resize', async ({
  page,
}, testInfo) => {
  await page.setViewportSize({ height: 800, width: 1_280 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');
  await page.addStyleTag({
    content: 'nextjs-portal { display: none !important; }',
  });

  await page
    .getByRole('button', {
      name: ACCOUNT_MENU_LABEL,
    })
    .click();
  await page.getByRole('menuitem', { name: CREDENTIALS_LABEL }).click();
  const credentialsDialog = page.getByRole('dialog', {
    name: CREDENTIAL_DIALOG_LABEL,
  });
  await expect(credentialsDialog).toBeVisible();
  const title = credentialsDialog.getByRole('heading', {
    name: CREDENTIAL_DIALOG_LABEL,
  });
  await expect(title).toBeFocused();
  await expect(title).toHaveCSS('outline-style', 'none');
  await page.screenshot({
    animations: 'disabled',
    path: testInfo.outputPath('credential-modal-final.png'),
  });

  await page.setViewportSize({ height: 900, width: 768 });
  await page.screenshot({
    animations: 'disabled',
    path: testInfo.outputPath('credential-modal-final-tablet.png'),
  });
  await page.setViewportSize({ height: 812, width: 375 });
  const sidebarToggle = page.getByRole('button', {
    name: SIDEBAR_TOGGLE_LABEL,
  });
  await page.screenshot({
    animations: 'disabled',
    path: testInfo.outputPath('credential-modal-final-mobile.png'),
  });
  await page.keyboard.press('Escape');
  await expect(sidebarToggle).toBeFocused();
});

test('mobile drawer truncates long authenticated names without overflowing', async ({
  page,
}) => {
  const name = 'Student With An Exceptionally Long Display Name';
  await page.setViewportSize({ height: 812, width: 320 });
  await mockSession(page, { email: 'student@example.com', name });
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');

  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  const identity = page.getByTestId('sidebar-user-identity');
  const label = identity.getByText(name);
  await expect(label).toBeVisible();
  await expect(label).toHaveCSS('overflow', 'hidden');
  await expect(label).toHaveCSS('text-overflow', 'ellipsis');
  await expect(label).toHaveCSS('white-space', 'nowrap');
  await expect
    .poll(async () =>
      label.evaluate((element) => element.scrollWidth > element.clientWidth),
    )
    .toBe(true);
  const box = await identity.boundingBox();
  expect((box?.x ?? Infinity) + (box?.width ?? Infinity)).toBeLessThanOrEqual(
    320,
  );
});

test('mobile keeps the account menu available when authenticated identity is unavailable', async ({
  page,
}) => {
  await page.setViewportSize({ height: 812, width: 320 });
  await mockSession(page, {});
  await mockModels(page);
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');

  await expect(page.getByRole('button', { name: 'Одјави се' })).toHaveCount(0);
  await expect(
    page.getByRole('button', { name: CREDENTIALS_LABEL }),
  ).toHaveCount(0);

  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  const accountTrigger = page.getByRole('button', {
    name: 'Корисничко мени: Сметка',
  });

  await expect(accountTrigger).toContainText('Сметка');
  await accountTrigger.click();
  await expect(
    page.getByRole('menuitem', { name: CREDENTIALS_LABEL }),
  ).toBeVisible();
  await expect(page.getByRole('menuitem', { name: 'Одјави се' })).toBeVisible();
});

test('phones show the questions left and name the switches', async ({
  page,
}, testInfo) => {
  await page.setViewportSize({ height: 812, width: 375 });
  await mockSession(page);
  await mockModels(page, {
    catalog: SPONSORED_CATALOG,
    credentialProviders: [],
  });
  await installMockChatState(page, { streamUrl: STREAM_URL });
  await page.goto('/');

  await expect(page.getByTestId('composer-single-model')).toContainText(
    '3 прашања',
  );
  await expect(page.getByTestId('composer-model')).toHaveCount(0);
  await expect(page.getByTestId('composer-reasoning')).toHaveText(
    'Размислување',
  );
  await expect(page.getByTestId('composer-web-search')).toHaveText('Веб');
  // Everything fits without sliding the row.
  for (const width of [360, 375, 390]) {
    await page.setViewportSize({ height: 812, width });
    expect(
      await page
        .getByTestId('composer-chip-scroll')
        .evaluate((row) => row.scrollWidth <= row.clientWidth),
    ).toBe(true);
  }
  await page.getByTestId('composer-single-model').tap();
  await expect(page.getByTestId('quota-popover')).toContainText('Уште 3 од');
  await page.screenshot({
    animations: 'disabled',
    path: testInfo.outputPath('sponsored-selector-mobile.png'),
  });
  // Typing still reaches the message field.
  await page.keyboard.type('zdravo');
  await expect(page.getByTestId('composer-input')).toHaveValue('zdravo');
});

/* eslint-enable camelcase -- end catalog wire fixtures. */

test('mobile sharing opens the system share menu with the link', async ({
  page,
}) => {
  await page.addInitScript(() => {
    Object.assign(navigator, {
      share: (data: ShareData) => {
        document.documentElement.dataset['shared'] = data.url;
        return Promise.resolve();
      },
    });
  });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: 'conversation-1', model: null, title: CONVERSATION_TITLE },
    ],
    streamUrl: STREAM_URL,
  });
  await page.context().route('**/api/chat/*/share', async (route) => {
    await route.fulfill({ json: { shareToken: 'token-1' } });
  });
  await page.goto('/?c=conversation-1');
  const menu = page.getByRole('button', {
    exact: true,
    name: 'Дејства за разговорот: Споделен разговор',
  });
  const shareItem = page.getByRole('menuitem', { name: 'Споделен разговор' });
  const send = page.getByRole('button', { name: 'Испрати ја врската' });
  await menu.click();
  await shareItem.click();
  await expect(send).toBeVisible();
  // Closing the dialog leads back to the button that opened it.
  await page.keyboard.press('Escape');
  await expect(menu).toBeFocused();
  await menu.click();
  await shareItem.click();
  await expect(send).toBeVisible();
  // On a tablet the three actions stay inside the dialog.
  await page.setViewportSize({ height: 1_000, width: 820 });
  // Measured together, since the dialog moves for a moment after the resize.
  await expect
    .poll(() =>
      page.getByRole('dialog').evaluate((dialog) => {
        const box = dialog.getBoundingClientRect();
        return [...dialog.querySelectorAll('button')].filter((button) => {
          const { left, right } = button.getBoundingClientRect();
          return left < box.left || right > box.right;
        }).length;
      }),
    )
    .toBe(0);

  await send.click();

  await expect(page.locator('html')).toHaveAttribute(
    'data-shared',
    `${new URL(page.url()).origin}/share/token-1`,
  );
});

test('a long conversation list scrolls inside the mobile drawer', async ({
  page,
}) => {
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: Array.from({ length: 40 }, (_, index) => ({
      id: `conversation-${String(index)}`,
      model: null,
      title: `Разговор број ${String(index)}`,
    })),
    streamUrl: STREAM_URL,
  });
  await page.goto('/');
  await page.getByRole('button', { name: SIDEBAR_TOGGLE_LABEL }).click();
  const drawer = page.getByRole('dialog', { name: SIDEBAR_DIALOG_LABEL });

  await expect(
    drawer.getByRole('button', { name: ACCOUNT_MENU_LABEL }),
  ).toBeInViewport({ ratio: 1 });

  const last = drawer.getByText('Разговор број 39');
  await last.scrollIntoViewIfNeeded();

  await expect(last).toBeInViewport();
  await expect(
    drawer.getByRole('button', { name: 'Нов разговор' }),
  ).toBeInViewport();
});

test('the language can be changed inside an open conversation', async ({
  page,
}) => {
  await page.setViewportSize({ height: 640, width: 320 });
  await mockSession(page);
  await mockModels(page);
  await installMockChatState(page, {
    conversations: [
      { id: CONVERSATION_ID, model: null, title: CONVERSATION_TITLE },
    ],
    streamUrl: STREAM_URL,
  });
  await page.goto(`/?c=${CONVERSATION_ID}`);
  await page
    .getByRole('banner')
    .getByRole('button', { name: 'Дејства за разговорот' })
    .click();
  await page.getByRole('menuitemradio', { name: 'Türkçe' }).click();

  await expect(page.getByPlaceholder('Bir mesaj yaz…')).toBeVisible();
  await expect(page.locator('html')).toHaveAttribute('lang', 'tr');

  await page
    .getByRole('banner')
    .getByRole('button', { name: 'Sohbet işlemleri' })
    .click();
  await expect(
    page.getByRole('menuitemradio', { name: 'English' }),
  ).toBeInViewport({ ratio: 1 });
});
