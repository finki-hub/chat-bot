import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { MessageResponse } from '@/components/ai-elements/message';

describe('numbered lists in answers', () => {
  it('keeps the usual numbers beside the text', () => {
    render(<MessageResponse>{'3. Плати го надоместокот.'}</MessageResponse>);

    const list = screen.getByRole('list');

    expect(list).toHaveAttribute('start', '3');
    expect(list).not.toHaveAttribute('data-wide-marker');
  });

  it('makes room for a year that reads as a list number', () => {
    render(
      <MessageResponse>{'2026. година е последна за упис.'}</MessageResponse>,
    );

    const list = screen.getByRole('list');

    expect(list).toHaveAttribute('start', '2026');
    expect(list).toHaveAttribute('data-wide-marker');
  });
});
