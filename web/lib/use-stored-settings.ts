import { useEffect, useState } from 'react';

import { fireAndForget } from '@/lib/async';
import { useUiStore } from '@/lib/ui-store';

// Reads the settings saved in this browser. False until they are in place, so
// the chat never starts with the default model or conversation.
export const useStoredSettings = (): boolean => {
  const [ready, setReady] = useState(() => useUiStore.persist.hasHydrated());

  useEffect(() => {
    let mounted = true;

    const rehydrate = async (): Promise<void> => {
      try {
        await useUiStore.persist.rehydrate();
      } finally {
        if (mounted) {
          setReady(true);
        }
      }
    };

    fireAndForget(rehydrate());

    return () => {
      mounted = false;
    };
  }, []);

  return ready;
};
