import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import { selectCourses } from '@/lib/course-widget';
import { type ChatWidget, parseWidgets } from '@/lib/widgets';

const course: ChatWidget = {
  abbreviation: 'ВебП',
  accreditation: '2023',
  assistants: ['Бојана Маројевиќ'],
  code: 'F23L3W024',
  credits: 6,
  elective: ['СИИС', 'ИМБ'],
  mandatory: ['КН', 'ПИТ'],
  name: 'Веб програмирање',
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
      name: 'Веб програмирање',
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

    expect(selected?.name).toBe('Веб програмирање');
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

    const card = screen.getByRole('region', { name: 'Веб програмирање' });

    expect(card).toHaveTextContent('F23L3W024');
    expect(card).toHaveTextContent('5 (зимски)');
    expect(card).toHaveTextContent('6 ЕКТС');
    expect(card).toHaveTextContent('Задолжителен на:КНПИТ');
    expect(card).toHaveTextContent('Професори: Костадин Мишев, Ристе Стојанов');
    expect(card).not.toHaveTextContent('Перзистентност');

    await user.click(
      within(card).getByRole('button', { name: 'Теми по недели (2)' }),
    );

    expect(card).toHaveTextContent('Перзистентност');
    expect(card).toHaveTextContent('Вежби: JPA мапирање');
  });
});
