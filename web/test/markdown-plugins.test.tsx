import { render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { MessageResponse } from '@/components/ai-elements/message';

describe('MessageResponse', () => {
  it('draws a formula once its library has loaded', async () => {
    const { container } = render(
      <MessageResponse>{'Збирот е $$x^2$$.'}</MessageResponse>,
    );

    expect(screen.getByText(/Збирот е/u)).toBeInTheDocument();

    await waitFor(() => {
      expect(container.querySelector('.katex')).not.toBeNull();
    });
  });
});
