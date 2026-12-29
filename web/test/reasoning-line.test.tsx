import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { ReasoningLine } from '@/components/chat/reasoning-line';

describe('ReasoningLine', () => {
  it('has a live label while the model thinks', () => {
    render(<ReasoningLine streaming />);

    expect(screen.getByText('Размислување…')).toHaveClass('text-shimmer');
  });

  it('gives the time once finished', () => {
    render(<ReasoningLine durationMs={4_300} />);

    expect(screen.getByTestId('reasoning')).toHaveTextContent(
      'Размислување · 4,3 с',
    );
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
  });
});
