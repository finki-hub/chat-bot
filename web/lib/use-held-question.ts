import { useEffect, useRef, useState } from 'react';

type HeldQuestion = {
  // Waits for the answer being written, not for the models.
  readonly afterAnswer: boolean;
  readonly conversationId: null | string | undefined;
  readonly text: string;
};

type UseHeldQuestionOptions = Omit<HeldQuestion, 'afterAnswer'> & {
  // The student should see what went wrong before asking on.
  readonly answerFailed: boolean;
  readonly answerPending: boolean;
  readonly ready: boolean;
  readonly send: () => Promise<void>;
  // Nothing can answer any more, so the question must not go out later.
  readonly unanswerable: boolean;
};

// A question sent before the models loaded or while an answer is being written,
// held until it can be answered.
export const useHeldQuestion = ({
  answerFailed,
  answerPending,
  conversationId,
  ready,
  send,
  text,
  unanswerable,
}: UseHeldQuestionOptions) => {
  const [question, setQuestion] = useState<HeldQuestion | null>(null);
  // Editing the text or switching conversation takes the question back.
  if (
    question !== null &&
    (unanswerable ||
      (answerFailed && question.afterAnswer) ||
      question.text !== text ||
      question.conversationId !== conversationId)
  ) {
    setQuestion(null);
  }
  const held = question !== null;
  const pending = answerPending && question?.afterAnswer === true;

  const sendRef = useRef(send);
  useEffect(() => {
    sendRef.current = send;
  });
  const sendingRef = useRef(false);
  useEffect(() => {
    if (!held || !ready || pending || sendingRef.current) {
      return;
    }
    const release = async () => {
      sendingRef.current = true;
      try {
        await sendRef.current();
      } finally {
        sendingRef.current = false;
        setQuestion(null);
      }
    };
    void release();
  }, [held, pending, ready]);

  return {
    cancel: () => {
      setQuestion(null);
    },
    held,
    hold: (afterAnswer: boolean) => {
      setQuestion({ afterAnswer, conversationId, text });
    },
  };
};
