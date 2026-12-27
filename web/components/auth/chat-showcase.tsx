'use client';

/* Decorative sign-in showcase: a self-playing chat window that cycles through
   condensed real Q&A exchanges as if sent in one conversation. Entirely
   presentational — aria-hidden, pointer-events-none, nothing is interactive. */
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';

import {
  type Exchange,
  EXCHANGES,
  type ExchangeSource,
} from '@/components/auth/showcase-exchanges';
import { useLanguage, useT } from '@/lib/use-language';

const QUESTION_PAUSE_MS = 600;
const TYPING_MS = 1_300;
const ANSWER_DWELL_MS = 4_200;
const RESET_FADE_MS = 550;

const sleep = (ms: number) =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';

const prefersReducedMotion = () =>
  typeof matchMedia === 'function' && matchMedia(REDUCED_MOTION_QUERY).matches;

const subscribeToReducedMotion = (onChange: () => void) => {
  if (typeof matchMedia !== 'function') {
    return () => {};
  }
  const query = matchMedia(REDUCED_MOTION_QUERY);
  query.addEventListener('change', onChange);
  return () => {
    query.removeEventListener('change', onChange);
  };
};

const noReducedMotionOnServer = () => false;

const waitUntilVisible = async () => {
  if (!document.hidden) {
    return;
  }
  await new Promise<void>((resolve) => {
    const onChange = () => {
      if (document.hidden) {
        return;
      }

      document.removeEventListener('visibilitychange', onChange);
      resolve();
    };
    document.addEventListener('visibilitychange', onChange);
  });
};

/* Paces the loop: waits the given delay, then parks while the tab is hidden
   so exchanges never queue up in the background and dump on refocus. */
const pace = async (ms: number) => {
  await sleep(ms);
  await waitUntilVisible();
};

/* Renders [[text]] segments styled exactly like Streamdown's real message
   links (font-medium text-primary underline) but inert — plain spans inside
   a pointer-events-none window. */
const FAKE_LINK_PATTERN = /\[\[(?<label>[^[\]]+)\]\]/u;

const renderAnswer = (text: string) =>
  text.split(FAKE_LINK_PATTERN).map((part, index) =>
    index % 2 === 1 ? (
      <span
        className="font-medium text-primary underline"
        key={`${String(index)}-${part}`}
      >
        {part}
      </span>
    ) : (
      part
    ),
  );

const randomOrder = () => {
  const buffer = new Uint32Array(1);
  crypto.getRandomValues(buffer);
  return buffer[0] ?? 0;
};

const shuffled = <T,>(items: readonly T[]): T[] =>
  items
    .map((item) => ({ item, order: randomOrder() }))
    .sort((a, b) => a.order - b.order)
    .map(({ item }) => item);

const TypingDots = () => (
  <div className="flex items-center gap-1.5 motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-500">
    <span className="size-2 animate-bounce rounded-full bg-muted-foreground/60 [animation-delay:-300ms]" />
    <span className="size-2 animate-bounce rounded-full bg-muted-foreground/60 [animation-delay:-150ms]" />
    <span className="size-2 animate-bounce rounded-full bg-muted-foreground/60" />
  </div>
);

type ChatMessage = {
  key: string;
  role: 'assistant' | 'user';
  source?: ExchangeSource;
  text: string;
};

// With reduced motion the first exchange is shown at once, without the animation.
const staticMessages = (exchanges: readonly Exchange[]): ChatMessage[] =>
  exchanges.slice(0, 1).flatMap((exchange) => [
    { key: 'static-q', role: 'user', text: exchange.question },
    {
      key: 'static-a',
      role: 'assistant',
      source: exchange.source,
      text: exchange.answer,
    },
  ]);

export const ChatShowcase = () => {
  const t = useT();
  const exchanges = EXCHANGES[useLanguage()];
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  // slotReserved mounts the fixed-height indicator slot; typing fades the
  // dots in inside it without changing the layout
  const [slotReserved, setSlotReserved] = useState(false);
  const [typing, setTyping] = useState(false);
  const [fading, setFading] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const reducedMotion = useSyncExternalStore(
    subscribeToReducedMotion,
    prefersReducedMotion,
    noReducedMotionOnServer,
  );
  const shownMessages = useMemo(
    () => (reducedMotion ? staticMessages(exchanges) : messages),
    [exchanges, messages, reducedMotion],
  );

  useEffect(() => {
    if (reducedMotion) {
      return () => {};
    }
    let alive = true;
    const isAlive = () => alive;

    const playExchange = async (exchange: Exchange, index: number) => {
      // the indicator's space is reserved together with the question, so
      // the dots appearing later never shift the thread
      setMessages((current) => [
        ...current,
        { key: `${index}-q`, role: 'user', text: exchange.question },
      ]);
      setSlotReserved(true);
      await pace(QUESTION_PAUSE_MS);
      if (!isAlive()) {
        return;
      }
      setTyping(true);
      await pace(TYPING_MS);
      if (!isAlive()) {
        return;
      }
      setTyping(false);
      setSlotReserved(false);
      setMessages((current) => [
        ...current,
        {
          key: `${index}-a`,
          role: 'assistant',
          source: exchange.source,
          text: exchange.answer,
        },
      ]);
      await pace(ANSWER_DWELL_MS);
    };

    const resetThread = async () => {
      setFading(true);
      await pace(RESET_FADE_MS);
      if (!isAlive()) {
        return;
      }
      setMessages([]);
      setFading(false);
      await pace(400);
    };

    const run = async () => {
      // brief beat so the window is visible before the first message lands
      await pace(700);

      while (isAlive()) {
        for (const [index, exchange] of shuffled(exchanges).entries()) {
          if (!isAlive()) {
            return;
          }
          await playExchange(exchange, index);
        }

        if (!isAlive()) {
          return;
        }
        await resetThread();
      }
    };

    void run();

    return () => {
      alive = false;
      setMessages([]);
      setSlotReserved(false);
      setTyping(false);
      setFading(false);
    };
  }, [exchanges, reducedMotion]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el === null || typeof el.scrollTo !== 'function') {
      return;
    }
    el.scrollTo({
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      top: el.scrollHeight,
    });
    // deliberately not keyed on the typing state: the indicator fades into
    // space reserved at send time, so it must never trigger a scroll
  }, [shownMessages]);

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none flex h-full select-none flex-col overflow-hidden rounded-2xl border border-border bg-card"
    >
      <div className="flex shrink-0 items-center gap-2.5 border-b border-border/60 px-4 py-3">
        <img
          alt=""
          className="h-6 w-6 object-contain"
          height={24}
          src="/logo.png"
          width={24}
        />
        <span className="text-sm font-semibold tracking-tight">
          {t('app.pageTitle')}
        </span>
      </div>

      <div
        className="min-h-0 flex-1 overflow-y-auto px-4 pb-6 pt-5 [scrollbar-width:none] sm:px-5 [&::-webkit-scrollbar]:hidden"
        ref={scrollRef}
      >
        <div
          className={`space-y-4 transition-opacity duration-500 ${fading ? 'opacity-0' : 'opacity-100'}`}
        >
          {shownMessages.map((message) =>
            message.role === 'user' ? (
              <div
                className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-md bg-secondary px-4 py-2.5 text-pretty text-sm leading-relaxed shadow-sm motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-bottom-2 motion-safe:duration-500"
                key={message.key}
              >
                {message.text}
              </div>
            ) : (
              <div
                className="max-w-full space-y-3 text-sm leading-relaxed motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-bottom-2 motion-safe:duration-500"
                key={message.key}
              >
                <p>{renderAnswer(message.text)}</p>
                {message.source === undefined ? null : (
                  <div className="rounded-lg border border-border/70 bg-muted/20 p-3 motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-bottom-2 motion-safe:duration-500 motion-safe:fill-mode-both stagger-1">
                    <span className="rounded-full border border-border/70 px-1.5 py-0.5 text-[0.625rem] font-medium uppercase tracking-wide text-muted-foreground">
                      {message.source.type}
                    </span>
                    <p className="mt-2 line-clamp-2 text-sm font-medium leading-snug text-foreground">
                      {message.source.title}
                    </p>
                  </div>
                )}
              </div>
            ),
          )}
          {slotReserved ? (
            <div className="flex h-8 items-center">
              {typing ? <TypingDots /> : null}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
};
