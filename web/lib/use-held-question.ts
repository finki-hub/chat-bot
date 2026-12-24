import { useEffect, useRef, useState } from 'react';

type UseHeldQuestionOptions = {
  // Loading is over and no model can answer.
  readonly noneAvailable: boolean;
  readonly ready: boolean;
  readonly send: () => Promise<void>;
  readonly text: string;
};

// A question sent before the models loaded, held until one can answer it.
export const useHeldQuestion = ({
  noneAvailable,
  ready,
  send,
  text,
}: UseHeldQuestionOptions) => {
  const [question, setQuestion] = useState<null | string>(null);
  // Editing the text or switching conversation takes the question back.
  if (question !== null && (question !== text || noneAvailable)) {
    setQuestion(null);
  }
  const held = question !== null;

  const sendRef = useRef(send);
  useEffect(() => {
    sendRef.current = send;
  });
  useEffect(() => {
    if (!held || !ready) {
      return;
    }
    const release = async () => {
      try {
        await sendRef.current();
      } finally {
        setQuestion(null);
      }
    };
    void release();
  }, [held, ready]);

  return {
    held,
    hold: () => {
      setQuestion(text);
    },
  };
};
