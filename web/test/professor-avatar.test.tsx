import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { ProfessorAvatar } from '@/components/committee/committee-person-card';

describe('ProfessorAvatar', () => {
  it.each([
    ['https://finki.ukim.mk/wp-content/uploads/a.jpg', true],
    ['https://fzf.ukim.edu.mk/wp-content/uploads/a.jpg', false],
  ])('shows the photo from %s, or initials when it fails', (photo, small) => {
    render(
      <ProfessorAvatar
        name="Име Презиме"
        photo={photo}
      />,
    );
    const image = screen.getByAltText('');

    expect(image.getAttribute('src')?.includes('/_next/image')).toBe(small);

    fireEvent.error(image);

    expect(screen.getByText('ИП')).toBeVisible();
  });
});
