import { useLayoutEffect, useState } from 'react';

import { hasDraft } from '@/lib/composer-drafts';
import { isAfterBreak, markUsed } from '@/lib/conversation-activity';
import {
  addressedConversationId,
  writeConversationAddress,
} from '@/lib/conversation-address';
import { useUiStore } from '@/lib/ui-store';

// A followed link or bookmark, not a reloaded or restored tab.
const isFreshNavigation = (): boolean => {
  const [entry] = performance.getEntriesByType('navigation');
  return entry !== undefined && 'type' in entry && entry.type === 'navigate';
};

// Picks the conversation a page load opens: the one in the address, else the
// last one used. After a long break it starts a new one and offers the old.
const openStartingConversation = (): void => {
  const { activeConversationId, leaveForNow, setActiveConversationId } =
    useUiStore.getState();
  const addressed = addressedConversationId();
  const id = addressed ?? activeConversationId;
  const afterBreak =
    addressed === null
      ? isAfterBreak('browser')
      : isAfterBreak('tab') && !isFreshNavigation();
  const stale = id !== null && afterBreak && !hasDraft(id);

  if (stale) {
    leaveForNow(id);
  } else if (id !== activeConversationId) {
    setActiveConversationId(id);
  }
  writeConversationAddress(stale ? null : id, 'replace');
  markUsed();
};

export const useStartingConversation = (): boolean => {
  const [ready, setReady] = useState(false);

  useLayoutEffect(() => {
    openStartingConversation();
    setReady(true);
  }, []);

  return ready;
};
