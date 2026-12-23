import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { Thread } from '@/components/chat/thread';
import { localToday } from '@/lib/calendar';
import { starterQuestions } from '@/lib/starter-questions';

const FIRST_SUGGESTION = (starterQuestions(localToday())[0] ?? '').replaceAll(
  '\u{A0}',
  ' ',
);

describe('Thread suggestions', () => {
  it('shows suggestions when picking is available', () => {
    render(
      <Thread
        messages={[]}
        onPickSuggestion={vi.fn<(text: string) => void>()}
        status="ready"
      />,
    );

    expect(
      screen.getByRole('button', { name: FIRST_SUGGESTION }),
    ).toBeInTheDocument();
  });

  it('does not greet while an opened conversation loads', () => {
    render(
      <Thread
        hydrating
        messages={[]}
        onPickSuggestion={vi.fn<(text: string) => void>()}
        status="ready"
      />,
    );

    expect(
      screen.getByRole('status', { name: 'Се вчитува разговорот…' }),
    ).toBeInTheDocument();
    expect(screen.queryByText('Започни разговор')).not.toBeInTheDocument();
  });

  it('hides suggestions when picking is unavailable', () => {
    render(
      <Thread
        messages={[]}
        status="ready"
      />,
    );

    expect(
      screen.queryByRole('button', { name: FIRST_SUGGESTION }),
    ).not.toBeInTheDocument();
  });
});
