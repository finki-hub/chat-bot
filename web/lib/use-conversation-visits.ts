import { useEffect, useRef } from 'react';

import { isAfterBreak, markUsed } from '@/lib/conversation-activity';
import {
  addressedConversationId,
  writeConversationAddress,
} from '@/lib/conversation-address';
import { useUiStore } from '@/lib/ui-store';

type UseConversationVisitsOptions = {
  readonly onNewChat: () => void;
  readonly onSelect: (id: string) => void;
  readonly status: string;
};

// Text being written, in the composer or in an edited question.
const isWriting = (): boolean =>
  document.querySelector('[role="dialog"]') !== null ||
  [...document.querySelectorAll('textarea')].some(
    (field) => field.value.trim() !== '',
  );

// Follows the Back and Forward buttons, and starts a new conversation when the
// user returns to a tab left open for hours.
export const useConversationVisits = (
  options: UseConversationVisitsOptions,
) => {
  const optionsRef = useRef(options);
  useEffect(() => {
    optionsRef.current = options;
  });

  useEffect(() => {
    const onPopState = () => {
      if (location.pathname !== '/') {
        return;
      }
      const id = addressedConversationId();
      if (id === useUiStore.getState().activeConversationId) {
        return;
      }
      if (id === null) {
        optionsRef.current.onNewChat();
      } else {
        optionsRef.current.onSelect(id);
      }
    };
    // Hiding a window that already lost focus is not a later use of it.
    let away = false;
    const onLeave = () => {
      if (!away) {
        markUsed();
      }
      away = true;
    };
    const onReturn = () => {
      away = false;
      const { activeConversationId, leaveForNow } = useUiStore.getState();
      if (
        activeConversationId !== null &&
        optionsRef.current.status !== 'streaming' &&
        optionsRef.current.status !== 'submitted' &&
        isAfterBreak('tab') &&
        !isWriting()
      ) {
        leaveForNow(activeConversationId);
        writeConversationAddress(null, 'push');
      }
      markUsed();
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === 'hidden') {
        onLeave();
      } else {
        onReturn();
      }
    };

    addEventListener('popstate', onPopState);
    addEventListener('blur', onLeave);
    addEventListener('focus', onReturn);
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => {
      removeEventListener('popstate', onPopState);
      removeEventListener('blur', onLeave);
      removeEventListener('focus', onReturn);
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, []);
};
