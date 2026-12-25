import type { ReactNode } from 'react';

import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  Conversation,
  ConversationScrollButton,
} from '@/components/ai-elements/conversation';
import { Message, MessageContent } from '@/components/ai-elements/message';
import { createMediaQueryList } from '@/test/helpers/dom-stubs';

const stickToBottom = vi.hoisted(() => {
  type StickToBottomRootProps = {
    readonly children?: ReactNode;
    readonly initial?: boolean | ScrollBehavior;
    readonly resize?: ScrollBehavior;
  };
  const rootProps: StickToBottomRootProps[] = [];
  const scrollToBottom = vi.fn<(behavior?: ScrollBehavior) => void>();

  const Content = ({ children }: { readonly children?: ReactNode }) => (
    <div>{children}</div>
  );
  // A view of 100 pixels at the start of 500.
  const content = document.createElement('div');
  const scroller = document.createElement('div');
  Object.defineProperties(scroller, {
    clientHeight: { value: 100 },
    scrollHeight: { value: 500 },
  });

  const Root = ({ children, initial, resize }: StickToBottomRootProps) => {
    rootProps.push({ initial, resize });

    return <div>{children}</div>;
  };
  Root.Content = Content;

  return { content, Root, rootProps, scroller, scrollToBottom };
});

vi.mock('use-stick-to-bottom', () => ({
  StickToBottom: stickToBottom.Root,
  useStickToBottomContext: () => ({
    contentRef: { current: stickToBottom.content },
    scrollRef: { current: stickToBottom.scroller },
    scrollToBottom: stickToBottom.scrollToBottom,
  }),
}));

describe('ai-elements smoke', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        disconnect = vi.fn<() => void>();
        observe = vi.fn<() => void>();
      },
    );
    stickToBottom.rootProps.length = 0;
    stickToBottom.scrollToBottom.mockClear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders a Message with text content', () => {
    render(
      <Message from="assistant">
        <MessageContent>здраво свет</MessageContent>
      </Message>,
    );

    expect(screen.getByText('здраво свет')).toBeInTheDocument();
  });

  it('exposes an accessible scroll-to-bottom button', () => {
    render(<ConversationScrollButton />);

    expect(
      screen.getByRole('button', { name: 'Скролувај до најновата порака' }),
    ).toHaveClass('pointer-coarse:size-11');
  });

  it('uses instant scrolling when reduced motion is requested', async () => {
    vi.stubGlobal('matchMedia', (query: string) =>
      createMediaQueryList(query === '(prefers-reduced-motion: reduce)', query),
    );

    render(
      <Conversation>
        <div />
      </Conversation>,
    );
    render(<ConversationScrollButton />);

    await userEvent.click(
      screen.getByRole('button', { name: 'Скролувај до најновата порака' }),
    );

    expect(stickToBottom.rootProps.at(-1)).toMatchObject({
      initial: 'instant',
      resize: 'instant',
    });
    expect(stickToBottom.scrollToBottom).toHaveBeenCalledWith('instant');
  });
});
