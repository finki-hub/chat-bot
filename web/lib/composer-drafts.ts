import { useCallback, useState } from 'react';

import { readStored, writeStored } from '@/lib/browser-storage';

const STORAGE_KEY = 'finkiHub.drafts';
const NEW_CONVERSATION = 'new';

type Drafts = ReadonlyMap<string, string>;

const readDrafts = (): Drafts => {
  try {
    const stored: unknown = JSON.parse(
      readStored('sessionStorage', STORAGE_KEY) ?? '{}',
    );
    return typeof stored === 'object' && stored !== null
      ? new Map(
          Object.entries(stored).filter(
            (entry): entry is [string, string] => typeof entry[1] === 'string',
          ),
        )
      : new Map();
  } catch {
    return new Map();
  }
};

export const hasDraft = (conversationId: null | string): boolean =>
  (readDrafts().get(conversationId ?? NEW_CONVERSATION) ?? '').trim() !== '';

export const clearDrafts = (): void => {
  writeStored('sessionStorage', STORAGE_KEY, null);
};

// Unsent text, kept per conversation for as long as the tab lives.
export const useDraft = (conversationId: null | string) => {
  const [drafts, setDrafts] = useState(readDrafts);
  const key = conversationId ?? NEW_CONVERSATION;

  const setDraft = useCallback(
    (text: string) => {
      const next = new Map(readDrafts());
      if (text === '') {
        next.delete(key);
      } else {
        next.set(key, text);
      }
      writeStored(
        'sessionStorage',
        STORAGE_KEY,
        next.size === 0 ? null : JSON.stringify(Object.fromEntries(next)),
      );
      setDrafts((current) => {
        const updated = new Map(current);
        updated.set(key, text);
        return updated;
      });
    },
    [key],
  );

  return [drafts.get(key) ?? '', setDraft] as const;
};
