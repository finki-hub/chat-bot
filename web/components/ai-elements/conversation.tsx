"use client";


import { useT } from '@/lib/use-language';
import { Button } from "@/components/ui/button";
import { usePresence } from "@/lib/use-presence";
import { cn } from "@/lib/utils";
import { ArrowDownIcon } from "lucide-react";
import type { ComponentProps } from "react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';

const prefersReducedMotion = () =>
  typeof matchMedia === 'function' && matchMedia(REDUCED_MOTION_QUERY).matches;

const usePrefersReducedMotion = () => {
  const [reducedMotion, setReducedMotion] = useState(prefersReducedMotion);

  useEffect(() => {
    if (typeof matchMedia !== 'function') {
      return;
    }

    const media = matchMedia(REDUCED_MOTION_QUERY);
    const handleChange = (event: MediaQueryListEvent) => {
      setReducedMotion(event.matches);
    };

    setReducedMotion(media.matches);
    media.addEventListener('change', handleChange);

    return () => {
      media.removeEventListener('change', handleChange);
    };
  }, []);

  return reducedMotion;
};

export type ConversationProps = ComponentProps<typeof StickToBottom>;

const QUESTION_GAP_PX = 16;
// A question longer than this share of the view leaves the rest to its answer.
const MAX_QUESTION_SHARE = 0.4;
const AT_END_PX = 70;

type Elements = { contentElement: HTMLElement; scrollElement: HTMLElement };

// Where the last question sits at the top of the view, so the answer below it
// is read from its start.
const questionScrollTop = ({
  contentElement,
  scrollElement,
}: Elements): number => {
  const question = [
    ...contentElement.querySelectorAll<HTMLElement>("[data-question]"),
  ].at(-1);

  if (question === undefined) {
    return Infinity;
  }

  const top = question.offsetTop - QUESTION_GAP_PX;
  const end = question.offsetTop + question.offsetHeight;

  return Math.max(top, end - scrollElement.clientHeight * MAX_QUESTION_SHARE);
};

// The page follows a growing answer only until its question reaches the top.
const restingScrollTop = (bottom: number, elements: Elements): number =>
  Math.min(bottom, questionScrollTop(elements));

export const Conversation = ({
  className,
  initial,
  resize,
  ...props
}: ConversationProps) => {
  const reducedMotion = usePrefersReducedMotion();
  const scrollBehavior = reducedMotion ? 'instant' : 'smooth';

  return (
    <StickToBottom
      className={cn("relative flex-1 overflow-y-hidden", className)}
      initial={initial ?? scrollBehavior}
      resize={resize ?? scrollBehavior}
      targetScrollTop={restingScrollTop}
      role="log"
      {...props}
    />
  );
};

export type ConversationContentProps = ComponentProps<
  typeof StickToBottom.Content
>;

export const ConversationContent = ({
  className,
  ...props
}: ConversationContentProps) => (
  <StickToBottom.Content
    // Relative, so screen-reader text scrolls with the messages instead of
    // stretching the box around them.
    className={cn("relative flex min-h-full flex-col px-4 py-6", className)}
    {...props}
  />
);

const toEnd = (bottom: number): number => bottom;

// Whether the end of the conversation is in view; the library calls the resting
// place under the last question the bottom.
const useAtEnd = (): boolean => {
  const { contentRef, scrollRef } = useStickToBottomContext();
  const [atEnd, setAtEnd] = useState(true);

  useEffect(() => {
    const content = contentRef.current;
    const scroller = scrollRef.current;

    if (content === null || scroller === null) {
      return;
    }

    const measure = () => {
      setAtEnd(
        scroller.scrollHeight - scroller.clientHeight - scroller.scrollTop <=
          AT_END_PX,
      );
    };
    const observer = new ResizeObserver(measure);
    observer.observe(content);
    observer.observe(scroller);
    scroller.addEventListener("scroll", measure, { passive: true });
    measure();

    return () => {
      observer.disconnect();
      scroller.removeEventListener("scroll", measure);
    };
  }, [contentRef, scrollRef]);

  return atEnd;
};

// Moves to a question just asked, wherever the reader was. One that waited for
// the last answer to finish comes on its own, so it leaves a reader who is
// still in that answer where they are.
export const ScrollToNewQuestion = ({
  busy,
  queued,
  questionId,
}: {
  busy: boolean;
  queued: boolean;
  questionId: string | undefined;
}) => {
  const conversation = useStickToBottomContext();
  const atEnd = useAtEnd();
  const lastIdRef = useRef(questionId);
  const wasBusyRef = useRef(false);

  // A new answer, also to an edited or repeated question, is read from its start.
  useLayoutEffect(() => {
    // The context changes while scrolling, which must not undo the arrow.
    if (busy && !wasBusyRef.current) {
      conversation.targetScrollTop = null;
    }

    wasBusyRef.current = busy;
  }, [busy, conversation]);

  // Before the page is painted, and so before it follows its new height.
  useLayoutEffect(() => {
    if (questionId === undefined || questionId === lastIdRef.current) {
      return;
    }

    lastIdRef.current = questionId;

    if (queued && !atEnd) {
      conversation.stopScroll();
      return;
    }

    conversation.targetScrollTop = null;
    void conversation.scrollToBottom();
  }, [atEnd, conversation, queued, questionId]);

  return null;
};

export type ConversationScrollButtonProps = ComponentProps<typeof Button>;

export const ConversationScrollButton = ({
  className,
  ...props
}: ConversationScrollButtonProps) => {
  const t = useT();

  const conversation = useStickToBottomContext();
  const atEnd = useAtEnd();
  const reducedMotion = usePrefersReducedMotion();
  const { exiting, mounted } = usePresence(!atEnd, reducedMotion ? 0 : 150);

  // First to a question further down, then to the end, which it follows until
  // the next question.
  const handleScrollToBottom = useCallback(() => {
    const contentElement = conversation.contentRef.current;
    const scrollElement = conversation.scrollRef.current;
    const questionBelow =
      contentElement !== null &&
      scrollElement !== null &&
      questionScrollTop({ contentElement, scrollElement }) >
        scrollElement.scrollTop + AT_END_PX;
    conversation.targetScrollTop = questionBelow ? null : toEnd;

    if (reducedMotion) {
      void conversation.scrollToBottom('instant');
      return;
    }

    void conversation.scrollToBottom();
  }, [conversation, reducedMotion]);

  return (
    mounted && (
      <Button
        aria-label={t('conversation.scrollToLatest')}
        className={cn(
          // Beside the messages where there is room, else at their edge.
          "absolute bottom-4 right-[max(1rem,calc(50%-28rem))] rounded-full pointer-coarse:size-11 dark:bg-background dark:hover:bg-muted motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-150",
          exiting && "motion-safe:opacity-0",
          className
        )}
        inert={exiting}
        onClick={handleScrollToBottom}
        size="icon"
        type="button"
        variant="outline"
        {...props}
      >
        <ArrowDownIcon
          aria-hidden="true"
          className="size-4"
        />
      </Button>
    )
  );
};
