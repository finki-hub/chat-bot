import { render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const INTRO = /Збирот е/u;

describe('MessageResponse', () => {
  // Each formula starts without the library another one has loaded.
  beforeEach(() => {
    vi.resetModules();
  });

  it.each(['Збирот е $$x^2$$.', 'Збирот е:\n\n```math\nx^2\n```'])(
    'draws the formula in %j once its library has loaded',
    async (answer) => {
      const { MessageResponse } =
        await import('@/components/ai-elements/message');
      const { container } = render(<MessageResponse>{answer}</MessageResponse>);

      expect(screen.getByText(INTRO)).toBeInTheDocument();
      expect(container.querySelector('.katex')).toBeNull();

      await waitFor(() => {
        expect(container.querySelector('.katex')).not.toBeNull();
      });
    },
  );
});
