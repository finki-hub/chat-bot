import { fireEvent, render, screen } from '@testing-library/react';
import { SessionProvider } from 'next-auth/react';
import { describe, expect, it, vi } from 'vitest';

import { Header, type HeaderProps } from '@/components/shell/header';

const NEW_CHAT = 'Нов разговор';

const conversation: HeaderProps['conversation'] = {
  id: 'c1',
  messages: [],
  sharing: {
    state: { status: 'idle' },
  } as NonNullable<HeaderProps['conversation']>['sharing'],
  title: 'Упис',
};

const renderHeader = (props: Partial<HeaderProps>) =>
  render(
    <SessionProvider session={null}>
      <Header
        onToggleSidebar={vi.fn<() => void>()}
        {...props}
      />
    </SessionProvider>,
  );

describe('Header', () => {
  it('starts a new chat from an open conversation', () => {
    const onNewChat = vi.fn<() => void>();
    renderHeader({ conversation, onNewChat });

    fireEvent.click(screen.getByRole('button', { name: NEW_CHAT }));

    expect(onNewChat).toHaveBeenCalledOnce();
  });

  it('offers no new chat when none is open', () => {
    renderHeader({ onNewChat: vi.fn<() => void>() });

    expect(screen.queryByRole('button', { name: NEW_CHAT })).toBeNull();
  });
});
