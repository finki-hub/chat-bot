import { expect, type Page, test } from '@playwright/test';

import type { ChatWidget, TimetableEntry, Weekday } from '@/lib/widgets';

import { installMockChatState } from './helpers/chat-state';
import { mockModels } from './helpers/models';
import { startChatStreamServer, type UiChunk } from './helpers/sse';

const RESPONSE_ID = '99999999-8888-7777-6666-555555555555';
const ANSWER = [
  'Во понеделник имаш Линеарна алгебра од 10:00 во 203 (ТМФ), а во среда Компјутерски мрежи и безбедност.',
  'Првите парцијални испити се според [распоредот](https://finki.ukim.mk/?p=21779), а за уписот види https://finki.ukim.mk/?p=21777.',
].join(' ');
const SCREENSHOTS = process.env['WIDGET_SCREENSHOTS'];

const isoDaysAgo = (days: number): string =>
  // The cards count days in Skopje; Swedish dates are written as ISO ones.
  // eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
  new Date(Date.now() - days * 86_400_000).toLocaleDateString('sv-SE', {
    timeZone: 'Europe/Skopje',
  });

// Day | starts | ends | course | kind | room | staff
const CLASSES = `
Понеделник|10:00|11:45|Линеарна алгебра и примени|п|203 (ТМФ)|Марија Михова
Понеделник|12:00|13:45|Веројатност и статистика|ав|Б3.2 (Бараки)|Пеце Георгиев
Вторник|08:00|09:45|Алгоритми и податочни структури|лв|Лаб 215|Ана Мадевска Богдановска
Среда|10:00|11:45|Компјутерски мрежи и безбедност|п|203 (ТМФ)|Дејан Спасов
Среда|12:00|13:45|Алгоритми и податочни структури|п|117 (ТМФ)|Ана Мадевска Богдановска
Четврток|14:00|15:45|Оперативни системи|п|138 (ТМФ)|Димитар Трајанов
Четврток|16:00|17:45|Оперативни системи|ав|Б2.2 (Бараки)|Ристе Стојанов
Петок|09:00|10:45|Веројатност и статистика|п|200аб (ТМФ)|Пеце Георгиев
Петок|11:00|12:45|Линеарна алгебра и примени|ав|Б3.2 (Бараки)|Марија Михова
`;

const LINE_BREAK = /\r?\n/u;
const DAYS_LEFT = /за [456] дена/u;
const PF_MARKER = /marker=42\.000141,21\.405417/u;

const entries = (table: string): TimetableEntry[] =>
  table
    .trim()
    .split(LINE_BREAK)
    .map((line) => {
      const [
        day = '',
        starts = '',
        ends = '',
        course = '',
        kind = '',
        room = '',
        staff = '',
      ] = line.split('|', 7);

      return {
        course,
        day: day as Weekday,
        ends,
        groups: '2г-СИИС, 2г-КН, 2г-ИМБ, 2г-КИ/Ост, 2y-SEIS',
        kind,
        room,
        staff: [staff],
        starts,
      };
    });

const WIDGETS = [
  {
    end: '2027-01-15',
    entries: entries(CLASSES),
    start: '2026-10-10',
    type: 'timetable',
  },
  {
    board: 'огласи',
    items: [
      {
        excerpt:
          'Втората колоквиумска недела ќе се одржи во периодот 09.01.2027-16.01.2027, а јануарската испитна сесија од 18.01.2027 до 12.02.2027.',
        id: 21_779,
        published: isoDaysAgo(2),
        title:
          'Распоред за први парцијални испити во зимски семестар 2026/2027',
        url: 'https://finki.ukim.mk/?p=21779',
      },
      {
        excerpt:
          'Заверката на летниот и уписот на зимскиот семестар за II циклус ќе се врши од 02.11.2026 до 06.11.2026 на шалтерот на Студентската служба.',
        id: 21_777,
        published: isoDaysAgo(20),
        title:
          'Заверка и упис на семестар за втор циклус студии за учебната 2026/2027',
        url: 'https://finki.ukim.mk/?p=21777',
      },
      {
        id: 21_653,
        published: isoDaysAgo(60),
        title:
          'Продолжување на рокот за заверка на летен и упис на зимски семестар 2026/2027',
        url: 'https://finki.ukim.mk/?p=21653',
      },
    ],
    type: 'announcements',
  },
] satisfies ChatWidget[];

const PERSON_ANSWER = [
  'Проф. Бобан Јоксимоски има консултации во вторник и четврток од 14:00 до 16:00 во кабинетот Ф14.',
  'Предавањата му се во 203 во ТМФ, а зимскиот семестар трае до 15 јануари 2027.',
].join(' ');

const PERSON_WIDGETS = [
  {
    consultations:
      'https://consultations.finki.ukim.mk/display/boban.joksimoski',
    email: 'boban.joksimoski@finki.ukim.mk',
    institute: 'Институт за софтверско инженерство',
    name: 'Бобан Јоксимоски',
    office: 'Ф14',
    photo: 'https://finki.ukim.mk/wp-content/uploads/boban.jpg',
    position: 'Вонреден професор',
    profile: 'https://finki.ukim.mk/kadar/d-r-boban-joksimoski/',
    title: 'д-р',
    type: 'staff',
  },
  {
    name: 'Бобан Јоксимоски',
    slots: [
      {
        // Ends at midnight so the slot still counts as today whenever the test runs.
        date: isoDaysAgo(0),
        day: 'Вторник',
        ends: '23:59',
        place: 'Ф14, Online',
        starts: '22:00',
      },
      {
        date: isoDaysAgo(-2),
        day: 'Четврток',
        ends: '16:00',
        place: 'Ф14, Online',
        starts: '14:00',
      },
      {
        date: isoDaysAgo(-6),
        day: 'Понеделник',
        ends: '14:00',
        place: 'Ф14, Online',
        starts: '12:00',
      },
    ],
    type: 'consultations',
  },
  {
    rooms: [
      {
        booking:
          'https://mrbs.finki.ukim.mk/index.php?view=week&area=1&room=13',
        building: 'ТМФ',
        capacity: 60,
        directions: 'Нагоре по скалите, па десно, па десно',
        floor: '1',
        kind: 'Предавална',
        name: '203',
      },
    ],
    type: 'rooms',
  },
  {
    semesters: [
      {
        end: '2027-01-15',
        enrollmentEnd: '2026-09-23',
        enrollmentStart: '2026-09-15',
        kind: 'WINTER',
        start: '2026-10-01',
        year: '2026-27',
      },
    ],
    type: 'semester',
  },
] satisfies ChatWidget[];

const COURSE_ANSWER =
  '„Веб програмирање“ носи 6 ЕКТС-кредити и е во 5. семестар.';

const COURSE_WIDGETS = [
  {
    abbreviation: 'ВебП',
    accreditation: '2023',
    assistants: ['Бојана Маројевиќ', 'Дарко Сасански', 'Елена Атанасоска'],
    code: 'F23L3W024',
    credits: 6,
    elective: ['СИИС', 'ИМБ', 'КИ', 'ИЕ', 'SEIS'],
    mandatory: ['КН', 'ПИТ', 'ССП'],
    name: 'Веб програмирање',
    nameEn: 'Web programming',
    prerequisites:
      'Алгоритми и податочни структури или Примена на алгоритми и податочни структури',
    professors: ['Костадин Мишев', 'Ристе Стојанов', 'Сашо Граматиков'],
    semester: 5,
    type: 'course',
  },
  {
    code: 'F23L3W024',
    type: 'courseTopics',
    weeks: [
      { lecture: 'Вовед и запознавање со Spring рамката', week: 1 },
      {
        exercise: 'Имплементација на ЈЕЕ сервлети и филтри',
        lecture: 'ЈЕЕ Сервлети и Филтри',
        week: 2,
      },
      {
        exercise: 'Имплементација на Spring MVC контролери',
        lecture: 'Spring MVC',
        week: 3,
      },
    ],
  },
] satisfies ChatWidget[];

const examDay = (days: number): string =>
  isoDaysAgo(-days).split('-').toReversed().join('.');

const EXAM_ANSWER = [
  'Во јануарската сесија:',
  '| Предмет | Датум | Време |\n| --- | --- | --- |',
  `| Математика 3 | ${examDay(5)} | 12:00 |\n| Веб програмирање | ${examDay(9)} | по договор |`,
  `Сесијата трае од ${examDay(3)} до ${examDay(28)}.`,
]
  .join('\n\n')
  .replace('| --- |\n\n', '| --- |\n');

const EXAM_WIDGETS = [
  {
    items: [
      {
        buildings: ['ТМФ', 'Бараки'],
        date: isoDaysAgo(-5),
        ends: '15:00',
        rooms: '117, 138, 200аб, 215, Б1, Б2.2',
        session: 'Јануари',
        starts: '12:00',
        title: 'Математика 3',
      },
      {
        date: isoDaysAgo(-9),
        session: 'Јануари',
        title: 'Веб програмирање',
      },
    ],
    type: 'exams',
  },
  {
    items: [
      { ends: isoDaysAgo(-28), session: 'Јануари', starts: isoDaysAgo(-3) },
    ],
    type: 'examSessions',
  },
] satisfies ChatWidget[];

const chunks = (
  answer = ANSWER,
  widgets: ChatWidget[] = WIDGETS,
): UiChunk[] => [
  {
    messageMetadata: { inferenceModel: 'gpt-6-luna', responseId: RESPONSE_ID },
    type: 'start',
  },
  { id: 'a', type: 'text-start' },
  { delta: answer, id: 'a', type: 'text-delta' },
  { id: 'a', type: 'text-end' },
  { messageMetadata: { widgets }, type: 'message-metadata' },
  { type: 'finish' },
];

const ask = async (
  page: Page,
  url: string,
  {
    expected = 'Линеарна алгебра',
    question = 'Кој е мојот распоред за 2г-КН?',
  }: { expected?: string; question?: string } = {},
): Promise<void> => {
  await page.route('**/api/health', async (route) => {
    await route.fulfill({
      body: '{}',
      contentType: 'application/json',
      status: 200,
    });
  });
  await mockModels(page);
  await installMockChatState(page, { streamUrl: url });
  await page.goto('/');
  await page.getByTestId('composer-input').fill(question);
  await page.getByTestId('composer-input').press('Enter');
  await expect(page.getByTestId('answer-text')).toContainText(expected);
};

const savedMessage = (
  id: string,
  role: 'assistant' | 'user',
  text: string,
) => ({
  id,
  metadata: role === 'assistant' ? { widgets: COURSE_WIDGETS } : {},
  parts: [{ text, type: 'text' as const }],
  role,
});

const shoot = async (page: Page, name: string): Promise<void> => {
  if (SCREENSHOTS === undefined) {
    return;
  }

  await page.getByTestId('chat-widgets').scrollIntoViewIfNeeded();
  await page.screenshot({ fullPage: true, path: `${SCREENSHOTS}/${name}.png` });
};

const shootWidgets = async (page: Page, name: string): Promise<void> => {
  if (SCREENSHOTS === undefined) {
    return;
  }

  // Lets the theme's color transition finish.
  await page.evaluate(async () => {
    await Promise.all(
      document.getAnimations().map(async (animation) => animation.finished),
    );
  });
  await page
    .getByTestId('chat-widgets')
    .screenshot({ path: `${SCREENSHOTS}/${name}.png` });
};

test.describe('chat widgets', () => {
  test('shows the timetable and announcement cards under the answer', async ({
    page,
  }) => {
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks(),
      tail: [],
    });

    try {
      await ask(page, server.url);
      const timetable = page.getByTestId('widget-timetable');

      await expect(timetable).toContainText('Распоред на часови');
      await expect(timetable).toContainText('10.10.2026 – 15.01.2027');
      await expect(timetable).toContainText('Предавања');
      await expect(timetable).not.toContainText('11:00–12:45');
      await shoot(page, 'desktop-collapsed');

      await timetable
        .getByRole('button', { name: 'Прикажи ги сите (9)' })
        .click();
      await expect(timetable).toContainText('11:00–12:45');

      const cards = page.getByTestId('widget-announcements').getByRole('link');
      // The third announcement is not mentioned in the answer, so it gets no card.
      await expect(cards).toHaveCount(2);
      await expect(cards.first()).toHaveAttribute(
        'href',
        'https://finki.ukim.mk/?p=21779',
      );
      await expect(cards.first()).toContainText('Ново');
      await expect(cards.nth(1)).not.toContainText('Ново');
      await shoot(page, 'desktop-expanded');

      const downloadEvent = page.waitForEvent('download');
      await timetable
        .getByRole('button', { name: 'Додај во календар' })
        .click();
      const download = await downloadEvent;
      const stream = await download.createReadStream();
      const parts: Buffer[] = [];

      for await (const part of stream) {
        parts.push(Buffer.from(part as Uint8Array));
      }

      const calendar = Buffer.concat(parts).toString('utf8');

      expect(calendar.match(/BEGIN:VEVENT/gu)).toHaveLength(9);
      expect(calendar).toContain('DTSTART;TZID=Europe/Skopje:20261012T100000');
      expect(calendar).toContain('RRULE:FREQ=WEEKLY;UNTIL=20270115T225959Z');
    } finally {
      await server.close();
    }
  });

  test('fits a phone screen in dark mode', async ({ page }) => {
    await page.setViewportSize({ height: 900, width: 390 });
    await page.emulateMedia({ colorScheme: 'dark' });
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks(),
      tail: [],
    });

    try {
      await ask(page, server.url);
      const widgets = page.getByTestId('chat-widgets');

      await expect(widgets).toBeVisible();
      const overflow = await page.evaluate(
        () =>
          document.documentElement.scrollWidth -
          document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
      // Phones have no hover to show the rest of a cut text.
      await expect(widgets.locator('.truncate')).toHaveCount(0);
      // Only the inner box scrolls; this one would push the messages away.
      const stretched = await page
        .getByRole('log')
        .evaluate((element) => element.scrollHeight - element.clientHeight);
      expect(stretched).toBeLessThanOrEqual(1);
      await shoot(page, 'mobile-dark');
    } finally {
      await server.close();
    }
  });

  test('shows the person, room and semester the answer talks about', async ({
    page,
  }) => {
    // The server would fetch the photo from finki.ukim.mk, however slow it is;
    // without it the card shows initials.
    await page.route('**/_next/image?*finki.ukim.mk*', async (route) => {
      await route.abort();
    });
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks(PERSON_ANSWER, PERSON_WIDGETS),
      tail: [],
    });

    try {
      await ask(page, server.url, { expected: 'Јоксимоски' });
      const person = page.getByTestId('widget-person');

      await expect(person).toContainText('д-р, Вонреден професор');
      await expect(person).toContainText('БЈ');
      await expect(person).toContainText('Денес');
      await expect(
        person.getByRole('link', { name: 'Сите термини' }),
      ).toHaveAttribute(
        'href',
        'https://consultations.finki.ukim.mk/display/boban.joksimoski',
      );
      await expect(page.getByTestId('widget-rooms')).toContainText(
        'Нагоре по скалите',
      );
      await expect(page.getByTestId('widget-semester')).toContainText(
        'Зимски семестар 2026/27',
      );
      await shootWidgets(page, 'person-desktop');

      await page.getByRole('button', { name: 'Промени тема' }).click();
      await page.setViewportSize({ height: 900, width: 390 });
      const overflow = await page.evaluate(
        () =>
          document.documentElement.scrollWidth -
          document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
      await shootWidgets(page, 'person-mobile-dark');

      const downloadEvent = page.waitForEvent('download');
      await person.getByRole('button', { name: 'Додај во календар' }).click();
      const download = await downloadEvent;

      expect(download.suggestedFilename()).toBe('konsultacii-finki.ics');
    } finally {
      await server.close();
    }
  });

  test('shows the exams the answer dates and adds them to a calendar', async ({
    page,
  }) => {
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks(EXAM_ANSWER, EXAM_WIDGETS),
      tail: [],
    });

    try {
      await ask(page, server.url, { expected: 'Математика 3' });
      const exams = page.getByTestId('widget-exams');

      await expect(exams).toContainText(DAYS_LEFT);
      await expect(exams.getByRole('link', { name: 'ТМФ' })).toBeVisible();
      await expect(
        page.getByRole('button', { name: 'Преземи ја табелата' }),
      ).toBeVisible();
      await shoot(page, 'exams-desktop');

      for (const [card, file] of [
        [exams, 'ispiti-finki.ics'],
        [page.getByTestId('widget-exam-sessions'), 'ispitni-sesii-finki.ics'],
      ] as const) {
        const downloadEvent = page.waitForEvent('download');
        await card.getByRole('button', { name: 'Додај во календар' }).click();
        const download = await downloadEvent;

        expect(download.suggestedFilename()).toBe(file);
      }

      await page.getByRole('button', { name: 'Промени тема' }).click();
      await page.setViewportSize({ height: 900, width: 390 });
      const overflow = await page.evaluate(
        () =>
          document.documentElement.scrollWidth -
          document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
      await shootWidgets(page, 'exams-mobile-dark');
    } finally {
      await server.close();
    }
  });

  test('fits the fees of a semester on a narrow phone', async ({ page }) => {
    const fees = [
      { amount: 1_000, title: 'Специфики на студиска програма' },
      { amount: 100, title: 'Електронско запишување и заверување на семестар' },
      { amount: 350, title: 'Е-УКИМ' },
      { amount: 750, title: 'ИКСА' },
    ];
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks(
        'Се плаќаат 1.000 денари за специфики на студиската програма, 100 денари за електронско запишување и заверување на семестар, 350 денари за Е-УКИМ и 750 денари за ИКСА.',
        [
          {
            items: fees.map((fee, index) => ({
              ...fee,
              revenueCode: '723012',
              url: `https://payments.finki-hub.com/fee-${String(index)}/`,
              when: 'секој семестар',
            })),
            payee: 'Трезор на Министерството за финансии, 100000000063095',
            type: 'payments',
          },
        ],
      ),
      tail: [],
    });

    try {
      await page.setViewportSize({ height: 740, width: 320 });
      await ask(page, server.url, {
        expected: '1.000 денари',
        question: 'Што се плаќа за семестар?',
      });
      const card = page.getByTestId('widget-payments');

      await expect(card.getByRole('link')).toHaveCount(fees.length);
      const { height, overflow } = await card.evaluate((element) => ({
        height: element.getBoundingClientRect().height,
        overflow: element.scrollWidth - element.clientWidth,
      }));
      expect(overflow).toBeLessThanOrEqual(0);
      // All of them within one screen.
      expect(height).toBeLessThan(740);

      // With larger text the link goes below the title instead of over it.
      await page.addStyleTag({ content: 'html { font-size: 20px }' });
      const longTitle = await card
        .getByText('Специфики на студиска програма')
        .boundingBox();
      const link = await card.getByRole('link').first().boundingBox();
      expect(link?.y).toBeGreaterThanOrEqual(
        (longTitle?.y ?? 0) + (longTitle?.height ?? Infinity),
      );
    } finally {
      await server.close();
    }
  });

  test('keeps the account numbers of fees behind a button on a phone', async ({
    page,
  }) => {
    const fee = {
      account: 'ФИНКИ: 160016170078813',
      programme: '41',
      purposeCode: 'STDY',
      revenueCode: '723012',
    };
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks('Мирувањето на студиите чини 2.000 денари, а ИКСА е 750.', [
        {
          items: [
            {
              ...fee,
              amount: 2_000,
              title: 'Мирување на студиите',
              url: 'https://payments.finki-hub.com/study-freeze/',
            },
            {
              ...fee,
              amount: 750,
              title: 'ИКСА',
              url: 'https://payments.finki-hub.com/iksa/',
              when: 'секој семестар',
            },
          ],
          payee: 'Трезор на Министерството за финансии, 100000000063095',
          type: 'payments',
        },
      ]),
      tail: [],
    });

    try {
      await ask(page, server.url, {
        expected: '2.000 денари',
        question: 'Колку чини мирување?',
      });
      const card = page.getByRole('listitem', { name: 'Мирување на студиите' });
      const account = card.getByText('ФИНКИ: 160016170078813');
      const details = card.getByRole('button', { name: 'Детали' });

      await expect(account).toBeVisible();
      await expect(details).toBeHidden();
      await shootWidgets(page, 'payments-desktop');

      await page.setViewportSize({ height: 900, width: 390 });
      await expect(account).toBeHidden();
      await expect(
        card.getByRole('link', { name: 'Пополни уплатница' }),
      ).toBeVisible();
      await shootWidgets(page, 'payments-mobile');

      await details.click();
      await expect(details).toHaveAttribute('aria-expanded', 'true');
      await expect(account).toBeVisible();
    } finally {
      await server.close();
    }
  });

  test('eases cards in under a new answer', async ({ page }) => {
    await page.addInitScript(() => {
      addEventListener('animationstart', ({ target }) => {
        if (
          target instanceof HTMLElement &&
          target.dataset['testid'] === 'widget-timetable'
        ) {
          target.dataset['eased'] = 'true';
        }
      });
    });
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks().slice(0, 3),
      holdTail: true,
      tail: chunks().slice(3),
    });

    try {
      // The answer is on screen, still being written, before its cards come.
      await ask(page, server.url);
      server.releaseTail();
      await expect(page.getByTestId('widget-timetable')).toHaveAttribute(
        'data-eased',
        'true',
      );
    } finally {
      await server.close();
    }
  });

  test('changes the theme everywhere at once', async ({ page }) => {
    await mockModels(page);
    await installMockChatState(page, { streamUrl: 'http://127.0.0.1:9/' });
    await page.goto('/');
    await expect(page.getByTestId('composer-input')).toBeVisible();
    const toggle = page.getByRole('button', { name: 'Промени тема' });
    await expect(toggle).toBeVisible();

    const fading = await toggle.evaluate(
      async (button) =>
        new Promise<number>((resolve) => {
          new MutationObserver(() => {
            requestAnimationFrame(() => {
              resolve(
                document
                  .getAnimations()
                  .filter((animation) => animation instanceof CSSTransition)
                  .length,
              );
            });
          }).observe(document.documentElement, {
            attributeFilter: ['data-kb-theme'],
          });
          (button as HTMLButtonElement).click();
        }),
    );

    expect(fading).toBe(0);
  });

  test('shows the course the answer talks about with its weekly topics', async ({
    page,
  }) => {
    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks(COURSE_ANSWER, COURSE_WIDGETS),
      tail: [],
    });

    try {
      await ask(page, server.url, { expected: 'Веб програмирање' });
      const course = page.getByTestId('widget-course');

      await expect(course).toContainText('F23L3W024');
      // The answer gives the semester and credits, so the card leaves them out.
      await expect(course).not.toContainText('5 (зимски)');
      await expect(course).not.toContainText('6 ЕКТС');
      await shootWidgets(page, 'course-closed');
      await course
        .getByRole('button', { name: 'Повеќе: Веб програмирање' })
        .click();
      await expect(course).toContainText('Костадин Мишев');
      await course.getByRole('button', { name: 'Теми по недели (3)' }).click();
      await expect(course).toContainText('Spring MVC');
      await shootWidgets(page, 'course-desktop');

      await page.getByRole('button', { name: 'Промени тема' }).click();
      await page.setViewportSize({ height: 900, width: 390 });
      const overflow = await page.evaluate(
        () =>
          document.documentElement.scrollWidth -
          document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
      await shootWidgets(page, 'course-mobile-dark');
    } finally {
      await server.close();
    }
  });

  test('shows a course from an earlier answer without its facts', async ({
    page,
  }) => {
    const conversationId = '11111111-1111-4111-8111-111111111111';
    const conversation = {
      activeStream: null,
      id: conversationId,
      model: null,
      title: 'Веб програмирање',
    };

    await page.setViewportSize({ height: 1_000, width: 390 });
    await mockModels(page);
    await installMockChatState(page, {
      conversations: [conversation],
      histories: {
        [conversationId]: {
          conversation,
          messages: [
            savedMessage('q1', 'user', 'Кажи ми за Веб програмирање.'),
            savedMessage('a1', 'assistant', COURSE_ANSWER),
            savedMessage('q2', 'user', 'А кој го предава?'),
            savedMessage(
              'a2',
              'assistant',
              '„Веб програмирање“: Костадин Мишев.',
            ),
          ],
        },
      },
      streamUrl: 'http://127.0.0.1:9/',
    });
    await page.goto(`/?c=${conversationId}`);

    const cards = page.getByTestId('widget-course');
    await expect(cards).toHaveCount(2);
    await expect(cards.first()).toContainText('F23L3W024');
    await expect(cards.last()).not.toContainText('F23L3W024');

    const widths = await cards.evaluateAll((elements) =>
      elements.map((element) => element.getBoundingClientRect().width),
    );
    expect(widths[0]).toBe(widths[1]);

    if (SCREENSHOTS !== undefined) {
      await page.screenshot({ path: `${SCREENSHOTS}/course-repeated.png` });
    }
  });
});

test.describe('building maps', () => {
  test('shows a map for the building the question names', async ({ page }) => {
    // The map itself comes from openstreetmap.org, which the test does not depend on.
    await page.route('https://www.openstreetmap.org/**', async (route) => {
      await route.fulfill({ body: '', contentType: 'text/html', status: 200 });
    });

    const server = await startChatStreamServer({
      gapMs: 0,
      head: chunks('„ПФ“ во распоредот значи Педагошки факултет.', []),
      tail: [],
    });

    try {
      await ask(page, server.url, {
        expected: 'Педагошки факултет',
        question: 'Што е ПФ',
      });
      const card = page.getByTestId('widget-buildings');

      await expect(card).toContainText('Педагошки факултет (ПФ)');
      await expect(
        card.getByTitle('Мапа: Педагошки факултет (ПФ)'),
      ).toHaveAttribute('src', PF_MARKER);
      await expect(
        card.getByRole('link', { name: 'Отвори во Google Maps' }),
      ).toHaveAttribute(
        'href',
        'https://maps.google.com/?cid=17916382581966404991',
      );
      await shootWidgets(page, 'building-desktop');

      await page.setViewportSize({ height: 900, width: 390 });
      // Phones get a picture instead of the live map.
      await expect(card.locator('iframe')).toBeHidden();
      await expect
        .poll(() =>
          card
            .locator('img')
            .evaluate((image: HTMLImageElement) => image.naturalWidth),
        )
        .toBe(960);
      const overflow = await page.evaluate(
        () =>
          document.documentElement.scrollWidth -
          document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
      await shootWidgets(page, 'building-mobile');
    } finally {
      await server.close();
    }
  });
});
