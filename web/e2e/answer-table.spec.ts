import { expect, test } from '@playwright/test';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer, type UiChunk } from './helpers/sse';

const ANSWER_ID = 'txt-table-answer';
const LAST_CELL = 'Интернет технологии и сајбер безбедност (постдипломски)';
const TIMETABLE = [
  'Распоред:',
  '',
  '| Ден | Време | Предмет | Просторија | Група |',
  '|---|---|---|---|---|',
  '| [Понеделник](https://finki.ukim.mk) | 08:10–09:45 | Компјутерски мрежи и безбедност | Б3.2 (Бараки) | 2г-ПИТ-2 |',
  '| Вторник | 12:00–13:45 | Веб програмирање | Голем Амфитеатар (Анекс на МФ) | 3г-СИИС, 3г-КН, 3г-ИМБ |',
  `| Среда | 18:00–19:45 | Напредни мобилни и веб апликации | 203 (ТМФ) | ${LAST_CELL} |`,
].join('\n');

for (const width of [375, 1_280]) {
  test(`keeps words in table cells whole at ${String(width)}px`, async ({
    page,
  }, testInfo) => {
    const chatServer = await startChatStreamServer({
      gapMs: 0,
      head: [
        { type: 'start' },
        { id: ANSWER_ID, type: 'text-start' },
        { delta: TIMETABLE, id: ANSWER_ID, type: 'text-delta' },
      ] satisfies UiChunk[],
      tail: [{ id: ANSWER_ID, type: 'text-end' }, { type: 'finish' }],
    });
    await mockModels(page);
    await installMockChatState(page, { streamUrl: chatServer.url });
    await page.setViewportSize({ height: 900, width });
    await page.goto('/');
    await page.getByTestId('composer-input').fill('Распоред?');
    await page.getByTestId('composer-submit').click();

    for (const name of ['Понеделник', 'Вторник']) {
      const cell = page.getByRole('cell', { exact: true, name });
      await expect(cell).toBeVisible();
      const lines = await cell.evaluate((element) => {
        // The text itself: a link around it has a box of its own.
        let text: Node = element;
        while (text.firstChild !== null) {
          text = text.firstChild;
        }
        const range = document.createRange();
        range.selectNodeContents(text);
        return range.getClientRects().length;
      });
      expect(lines).toBe(1);
    }

    // On a phone the table is wider than its box, which scrolls sideways.
    const last = page.getByRole('cell', { name: LAST_CELL });
    await last.evaluate((element) => {
      element.scrollIntoView({ inline: 'end' });
    });
    await expect(last).toBeInViewport({ ratio: 0.9 });
    await page.screenshot({ path: testInfo.outputPath('table.png') });
    await chatServer.close();
  });
}
