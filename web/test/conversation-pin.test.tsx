import { render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { ConversationRow } from '@/lib/conversation-types';

import { ConversationList } from '@/components/shell/conversation-list';

import { chooseRowAction } from './helpers/conversation-row';

const { getAuthenticatedChatUserIdMock } = vi.hoisted(() => ({
  getAuthenticatedChatUserIdMock: vi
    .fn<() => Promise<string>>()
    .mockResolvedValue('api-user-1'),
}));

vi.mock('@/lib/env', () => ({
  API_BASE_URL: 'https://api:8880',
  CHAT_API_KEY: 'test-key',
  env: { API_BASE_URL: 'https://api:8880', CHAT_API_KEY: 'test-key' },
}));
vi.mock('@/lib/authenticated-chat-user', () => {
  class AuthenticationRequiredError extends Error {
    constructor() {
      super('Authentication required');
      this.name = 'AuthenticationRequiredError';
    }
  }

  return {
    AuthenticationRequiredError,
    getAuthenticatedChatUserId: getAuthenticatedChatUserIdMock,
  };
});

const CONVERSATION_ID = '00000000-0000-4000-8000-000000000123';
const noop = vi.fn<() => void>;

const rowFor = (pinned: boolean): ConversationRow => ({
  id: CONVERSATION_ID,
  model: null,
  ...(pinned && { pinned }),
  title: 'Упис',
});

describe('pinning in the sidebar', () => {
  it.each([
    [false, 'Зачувај', true],
    [true, 'Отстрани од зачувани', false],
  ])(
    'a row pinned=%s offers "%s" and asks for pinned=%s',
    async (pinned, label, next) => {
      const onPin = vi.fn<(id: string, pinned: boolean) => boolean>(() => true);
      render(
        <ConversationList
          activeId={null}
          conversations={[rowFor(pinned)]}
          onDelete={noop()}
          onPin={onPin}
          onRename={noop()}
          onSelect={noop()}
        />,
      );

      chooseRowAction(
        screen.getByTestId(`conversation-${CONVERSATION_ID}`),
        label,
      );

      await waitFor(() => {
        expect(onPin).toHaveBeenCalledExactlyOnceWith(CONVERSATION_ID, next);
      });
    },
  );

  it('offers no pin action without a handler', () => {
    render(
      <ConversationList
        activeId={null}
        conversations={[rowFor(false)]}
        onDelete={noop()}
        onRename={noop()}
        onSelect={noop()}
      />,
    );

    chooseRowAction(
      screen.getByTestId(`conversation-${CONVERSATION_ID}`),
      'Преименувај',
    );

    expect(
      screen.queryByRole('menuitem', { name: 'Зачувај' }),
    ).not.toBeInTheDocument();
  });
});

describe('saved conversations section', () => {
  it('stands apart from the date groups', () => {
    render(
      <ConversationList
        activeId={null}
        conversations={[
          { ...rowFor(true), updatedAt: '2026-01-01T09:00:00.000Z' },
          // Not saved yet, so it counts as today.
          { id: 'recent', model: null, title: 'Рокови' },
        ]}
        onDelete={noop()}
        onRename={noop()}
        onSelect={noop()}
      />,
    );

    const saved = screen.getByTestId('saved-conversations');

    expect(saved).toHaveAccessibleName('Зачувани');
    expect(saved).toHaveTextContent('Упис');
    expect(saved).not.toHaveTextContent('Рокови');
    expect(screen.getByRole('region', { name: 'Денес' })).not.toHaveAttribute(
      'data-testid',
    );
  });
});

const fetchMock = vi.fn<typeof fetch>();

const put = async (body: unknown): Promise<Response> => {
  const { PUT } = await import('@/app/api/chat/[id]/pin/route');

  return PUT(
    new Request(`https://localhost/api/chat/${CONVERSATION_ID}/pin`, {
      body: JSON.stringify(body),
      headers: { 'content-type': 'application/json' },
      method: 'PUT',
    }),
    { params: Promise.resolve({ id: CONVERSATION_ID }) },
  );
};

describe('/api/chat/[id]/pin', () => {
  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('pins the conversation for the signed-in user', async () => {
    fetchMock.mockResolvedValue(Response.json({}));

    const response = await put({ pinned: true });

    expect(response.status).toBe(204);

    const [url, init] = fetchMock.mock.calls[0] ?? [];

    expect(url).toBe(
      `https://api:8880/chat/state/conversations/${CONVERSATION_ID}/pin`,
    );
    expect(init?.method).toBe('PUT');
    expect(JSON.parse(init?.body as string)).toStrictEqual({
      pinned: true,
      // eslint-disable-next-line camelcase -- snake_case mirrors the Python API wire contract
      user_id: 'api-user-1',
    });
  });

  it('rejects a body without a boolean', async () => {
    const response = await put({ pinned: 'yes' });

    expect(response.status).toBe(400);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('passes on a missing conversation', async () => {
    fetchMock.mockResolvedValue(new Response(null, { status: 404 }));

    const response = await put({ pinned: false });

    expect(response.status).toBe(404);
  });
});
