import { useCallback, useState } from 'react';

// Whether the last answer was stopped, by the user or by leaving its
// conversation, until the next one starts.
export const useAnswerStopped = (
  conversationId: null | string,
  status: string,
) => {
  const busy = status === 'streaming' || status === 'submitted';
  const [answer, setAnswer] = useState({
    busy,
    conversationId,
    stopped: false,
  });
  if (answer.busy !== busy || answer.conversationId !== conversationId) {
    setAnswer({ busy, conversationId, stopped: !busy && answer.stopped });
  }

  const markStopped = useCallback(() => {
    setAnswer((current) => ({ ...current, stopped: true }));
  }, []);

  return [answer.stopped, markStopped] as const;
};
