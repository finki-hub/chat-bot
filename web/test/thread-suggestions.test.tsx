import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import { Thread } from '@/components/chat/thread';
import { localToday } from '@/lib/calendar';
import { translators } from '@/lib/i18n';
import { starterQuestions } from '@/lib/starter-questions';

const FIRST_SUGGESTION = translators
  .mk(starterQuestions(localToday())[0] ?? 'starter.credits')
  .replaceAll('\u{A0}', ' ');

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

  it('starts the question of a tapped topic without asking it', async () => {
    const onPick = vi.fn<(text: string) => void>();
    const onStart = vi.fn<(opening: string) => void>();
    render(
      <Thread
        messages={[]}
        onPickSuggestion={onPick}
        onStartQuestion={onStart}
        status="ready"
      />,
    );

    await userEvent.click(screen.getByRole('button', { name: 'Просторија…' }));

    expect(onStart).toHaveBeenCalledWith('Каде е просторијата ');
    expect(onPick).not.toHaveBeenCalled();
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

    expect(screen.getByRole('status')).toHaveTextContent(
      'Се вчитува разговорот…',
    );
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
