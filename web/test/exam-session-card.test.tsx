import { render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import {
  type ExamSessionsWidget,
  parseWidget,
  selectExamSessions,
} from '@/lib/widgets';

const january = {
  ends: '2027-02-12',
  session: '2026/2027 Јануари',
  starts: '2027-01-18',
};
const june = {
  ends: '2027-07-02',
  session: '2026/2027 Јуни',
  starts: '2027-06-02',
  url: 'https://data.finki-hub.com/exam-sessions/2026-2027-juni',
};
const sessions: ExamSessionsWidget = {
  items: [january, june],
  type: 'examSessions',
};

describe('exam session cards', () => {
  beforeEach(() => {
    vi.useFakeTimers({
      now: Temporal.Instant.from('2026-12-21T12:00:00Z').epochMilliseconds,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('keeps only checked sessions and schedule links', () => {
    expect(
      parseWidget({
        items: [
          { ...january, url: 'https://evil.example/exam-sessions/x' },
          june,
          { ...june, starts: '2027-08-01' },
        ],
        type: 'examSessions',
      }),
    ).toStrictEqual(sessions);
  });

  it('shows the sessions whose dates the answer gives', () => {
    expect(
      selectExamSessions([sessions], 'Сесијата е од 18.01.2027 до 12.02.2027.'),
    ).toStrictEqual([january]);
    expect(
      selectExamSessions(
        [sessions],
        'Почнува на 18 јануари, а јунската 02.06.',
      ),
    ).toStrictEqual([january, june]);
    expect(
      selectExamSessions([sessions], 'Јуни: 02.06.2027. Јануари: 18.01.2027.'),
    ).toStrictEqual([june, january]);
    expect(
      selectExamSessions([sessions], 'Минатата траеше до 12.02.2026.'),
    ).toStrictEqual([]);
    expect(
      selectExamSessions([sessions], 'Распоредот за 2025/2026 е објавен.'),
    ).toStrictEqual([]);
  });

  it('says when a session starts and whether its schedule is out', () => {
    render(
      <ChatWidgets
        answer="Јануарската е од 18.01.2027, а јунската од 02.06.2027."
        widgets={[sessions]}
      />,
    );

    const card = within(screen.getByTestId('widget-exam-sessions'));
    const [first] = card.getAllByRole('listitem');

    expect(first).toHaveTextContent('18.01.2027 – 12.02.2027');
    expect(first).toHaveTextContent('Почнува за 28 дена');
    expect(first).toHaveTextContent('Распоредот уште не е објавен.');
    expect(card.getByRole('link')).toHaveAttribute('href', june.url);
  });
});
