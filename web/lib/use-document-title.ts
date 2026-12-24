import { useEffect, useRef } from 'react';

import { t } from '@/lib/i18n';

type UseDocumentTitleOptions = {
  readonly failed: boolean;
  readonly status: string;
  readonly title: string;
};

// The tab says when an answer finished while the student was in another one.
export const useDocumentTitle = ({
  failed,
  status,
  title,
}: UseDocumentTitleOptions): void => {
  const busy = status === 'streaming' || status === 'submitted';
  // The connection dropped; the finished answer may still be loaded.
  const pending = status === 'error' && !failed;
  const wasBusyRef = useRef(false);
  const answeredRef = useRef(false);
  const titleRef = useRef(title);

  useEffect(() => {
    if (busy) {
      answeredRef.current = false;
    } else if (!pending && wasBusyRef.current) {
      answeredRef.current = document.hidden && !failed;
    }
    wasBusyRef.current = busy || (pending && wasBusyRef.current);
    titleRef.current = title;
    document.title = answeredRef.current ? t('app.answerReady') : title;
  }, [busy, failed, pending, title]);

  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.hidden) {
        return;
      }

      answeredRef.current = false;
      document.title = titleRef.current;
    };
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, []);
};
