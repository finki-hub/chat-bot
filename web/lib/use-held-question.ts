import { useEffect, useRef, useState } from 'react';

type HeldQuestion = {
  readonly conversationId: null | string | undefined;
  readonly text: string;
};

type UseHeldQuestionOptions = HeldQuestion & {
  readonly ready: boolean;
  readonly send: () => Promise<void>;
  // Nothing can answer any more, so the question must not go out later.
  readonly unanswerable: boolean;
};

// A question sent before the models loaded, held until one can answer it.
export const useHeldQuestion = ({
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
      question.text !== text ||
      question.conversationId !== conversationId)
  ) {
    setQuestion(null);
  }
  const held = question !== null;

  const sendRef = useRef(send);
  useEffect(() => {
    sendRef.current = send;
  });
  const sendingRef = useRef(false);
  useEffect(() => {
    if (!held || !ready || sendingRef.current) {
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
  }, [held, ready]);

  return {
    cancel: () => {
      setQuestion(null);
    },
    held,
    hold: () => {
      setQuestion({ conversationId, text });
    },
  };
};
