import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import type { MyUIMessage } from '@/lib/api-types';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import { courseListingUrl, selectCourses } from '@/lib/course-widget';
import { coursesShownBefore } from '@/lib/shown-courses';
import { type ChatWidget, parseWidgets } from '@/lib/widgets';

const WEB = 'Веб програмирање';
const MORE = `Повеќе: ${WEB}`;

const course: ChatWidget = {
  abbreviation: 'ВебП',
  accreditation: '2023',
  assistants: ['Бојана Маројевиќ'],
  code: 'F23L3W024',
  credits: 6,
  elective: ['СИИС', 'ИМБ'],
  mandatory: ['КН', 'ПИТ'],
  name: WEB,
  nameEn: 'Web programming',
  prerequisites: 'Алгоритми и податочни структури',
  professors: ['Костадин Мишев', 'Ристе Стојанов'],
  semester: 5,
  type: 'course',
};

const topics: ChatWidget = {
  code: 'F23L3W024',
  type: 'courseTopics',
  weeks: [
    { lecture: 'Вовед во Spring', week: 1 },
    { exercise: 'JPA мапирање', lecture: 'Перзистентност', week: 2 },
  ],
};

const courseAnswer = (id: string, text: string): MyUIMessage => ({
  id,
  metadata: { widgets: [course] },
  parts: [{ text, type: 'text' }],
  role: 'assistant',
});

describe('course widgets', () => {
  it('keeps only checked fields from stored metadata', () => {
    const [parsed] = parseWidgets([
      {
        ...course,
        code: 'not a code',
        credits: -1,
        semester: 1.5,
      },
    ]);

    expect(parsed).toStrictEqual({
      abbreviation: 'ВебП',
      accreditation: '2023',
      assistants: ['Бојана Маројевиќ'],
      elective: ['СИИС', 'ИМБ'],
      mandatory: ['КН', 'ПИТ'],
      name: WEB,
      nameEn: 'Web programming',
      prerequisites: 'Алгоритми и податочни структури',
      professors: ['Костадин Мишев', 'Ристе Стојанов'],
      type: 'course',
    });
  });

  it('selects a course the answer names by abbreviation and attaches its topics', () => {
    const [selected] = selectCourses([course, topics], {
      answer: 'ВебП носи 6 кредити.',
    });

    expect(selected?.name).toBe(WEB);
    expect(selected?.topics).toHaveLength(2);
  });

  it('matches an abbreviation only as written', () => {
    const ml: ChatWidget = {
      abbreviation: 'МУ',
      name: 'Машинско учење',
      type: 'course',
    };

    expect(
      selectCourses([ml], { answer: 'Кажи му на професорот.' }),
    ).toHaveLength(0);
    expect(
      selectCourses([ml], { answer: 'Кажи му: МУ носи 6 кредити.' }),
    ).toHaveLength(1);
  });

  it('falls back to the question when the answer does not name the course', () => {
    expect(
      selectCourses([course], {
        answer: 'Носи 6 кредити.',
        question: 'Колку кредити носи веб програмирање?',
      }),
    ).toHaveLength(1);
    expect(selectCourses([course], { answer: 'Носи 6 кредити.' })).toHaveLength(
      0,
    );
  });

  it('shows the course facts, programs and teachers', async () => {
    const user = userEvent.setup();
    render(
      <ChatWidgets
        answer="Веб програмирање е во петтиот семестар."
        widgets={[course, topics]}
      />,
    );

    const card = screen.getByRole('region', { name: WEB });

    expect(card).toHaveTextContent('F23L3W024');
    expect(card).toHaveTextContent('5 (зимски)');
    expect(card).toHaveTextContent('6 ЕКТС');
    expect(card).not.toHaveTextContent('Задолжителен на');

    await user.click(within(card).getByRole('button', { name: MORE }));

    expect(card).toHaveTextContent('Задолжителен на:КНПИТ');
    expect(card).toHaveTextContent('Професори: Костадин Мишев, Ристе Стојанов');
    expect(card).not.toHaveTextContent('Перзистентност');

    await user.click(
      within(card).getByRole('button', { name: 'Теми по недели (2)' }),
    );

    expect(card).toHaveTextContent('Перзистентност');
    expect(card).toHaveTextContent('Вежби: JPA мапирање');
  });

  it('links the course channels on Discord with the role that opens them', () => {
    const chat =
      'https://discord.com/channels/810997107376914444/888392850188935168';
    render(
      <ChatWidgets
        answer="Прашај во каналот за Веб програмирање."
        widgets={[
          {
            discord: [{ chat, role: 'ВебП' }],
            name: WEB,
            type: 'course',
          },
        ]}
      />,
    );

    const card = screen.getByRole('region', { name: WEB });

    expect(within(card).getByRole('link', { name: '#чет' })).toHaveAttribute(
      'href',
      chat,
    );
    expect(card).toHaveTextContent('Улога ВебП во „Канали и улоги“');
    expect(
      within(card).queryByRole('link', { name: '#материјали' }),
    ).toBeNull();
  });

  it('links the recordings page with the number of recordings', () => {
    const url =
      'https://recordings.finki-hub.com/courses/semester-5/veb-programiranje';
    render(
      <ChatWidgets
        answer="Има снимки од предавањата по Веб програмирање."
        widgets={[
          { name: WEB, recordings: { count: 24, url }, type: 'course' },
        ]}
      />,
    );

    const card = screen.getByRole('region', { name: WEB });

    expect(
      within(card).getByRole('link', { name: '24 снимки' }),
    ).toHaveAttribute('href', url);
  });

  it('links the course on the courses site by its code, or else its name', () => {
    render(
      <ChatWidgets
        answer="Веб програмирање е во петти семестар."
        widgets={[course]}
      />,
    );

    expect(
      within(screen.getByRole('region', { name: WEB })).getByRole('link', {
        name: 'Детали',
      }),
    ).toHaveAttribute(
      'href',
      'https://courses.finki-hub.com/?course=F23L3W024',
    );
    expect(courseListingUrl({ name: WEB, type: 'course' })).toBe(
      `https://courses.finki-hub.com/?course=${encodeURIComponent(WEB)}`,
    );
  });

  it('leaves out the credits, semester and links the answer already gives', () => {
    const url = 'https://recordings.finki-hub.com/courses/semester-5/veb';
    render(
      <ChatWidgets
        answer={`${WEB} носи 6 кредити и е во семестар 5. [Снимки](${url}/)`}
        widgets={[{ ...course, recordings: { count: 3, url } }]}
      />,
    );

    const card = screen.getByRole('region', { name: WEB });

    expect(card).not.toHaveTextContent('6 ЕКТС');
    expect(card).not.toHaveTextContent('Семестар');
    expect(card).toHaveTextContent('F23L3W024');
    expect(within(card).queryByText('3 снимки')).not.toBeInTheDocument();
  });

  it('keeps the facts when the answer may be about another course', () => {
    render(
      <ChatWidgets
        answer={`${WEB} и Бази на податоци носат по 6 кредити.`}
        widgets={[
          course,
          { ...course, code: 'F23L2W002', name: 'Бази на податоци' },
        ]}
      />,
    );

    expect(screen.getByRole('region', { name: WEB })).toHaveTextContent(
      '6 ЕКТС',
    );
  });

  it('keeps a fact the answer gives with another number', () => {
    render(
      <ChatWidgets
        answer={`${WEB} е во 15 семестар и носи 16 ЕКТС.`}
        widgets={[course]}
      />,
    );

    const card = screen.getByRole('region', { name: WEB });

    expect(card).toHaveTextContent('6 ЕКТС');
    expect(card).toHaveTextContent('Семестар');
  });

  it('starts as its name when the course was shown before', async () => {
    const user = userEvent.setup();
    render(
      <ChatWidgets
        answer={`${WEB} е во 5. семестар.`}
        shownCourses={new Set([WEB])}
        widgets={[course]}
      />,
    );

    const card = screen.getByRole('region', { name: WEB });

    expect(card).not.toHaveTextContent('F23L3W024');

    await user.click(within(card).getByRole('button', { name: MORE }));

    // Opened, it is complete, also with what the answer says.
    expect(card).toHaveTextContent('5 (зимски)');
    expect(card).toHaveTextContent('Костадин Мишев');
  });

  it('knows which courses earlier answers showed', () => {
    const before = coursesShownBefore([
      {
        id: 'question',
        parts: [{ text: `Кажи ми за ${WEB}.`, type: 'text' }],
        role: 'user',
      },
      courseAnswer('stopped', ''),
      courseAnswer('first', `${WEB} носи 6 кредити.`),
      courseAnswer('second', `${WEB} носи 6 кредити.`),
    ]);

    expect(before.get('first')?.size).toBe(0);
    expect(before.get('second')).toStrictEqual(new Set([WEB]));
  });

  it('drops a recordings link outside the recordings site', () => {
    const [parsed] = parseWidgets([
      {
        name: WEB,
        recordings: { count: 3, url: 'https://example.com/courses/x' },
        type: 'course',
      },
    ]);

    expect(parsed).toStrictEqual({ name: WEB, type: 'course' });
  });

  it('drops channel links outside the server', () => {
    const [parsed] = parseWidgets([
      {
        discord: [
          { chat: 'https://discord.com/channels/1/2', role: 'ВебП' },
          { chat: 'https://example.com/channels/1/2', role: 'ВебП' },
        ],
        name: WEB,
        type: 'course',
      },
    ]);

    expect(parsed).toStrictEqual({ name: WEB, type: 'course' });
  });
});
