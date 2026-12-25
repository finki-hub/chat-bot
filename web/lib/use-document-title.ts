import { useEffect, useLayoutEffect, useRef } from 'react';

import { t } from '@/lib/i18n';
import { SITE_TITLE } from '@/lib/site-metadata';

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
  const shownRef = useRef<null | string>(null);

  useEffect(() => {
    if (busy) {
      answeredRef.current = false;
    } else if (!pending && wasBusyRef.current) {
      answeredRef.current = document.hidden && !failed;
    }
    wasBusyRef.current = busy || (pending && wasBusyRef.current);
    titleRef.current = title;
    shownRef.current = answeredRef.current ? t('app.answerReady') : title;
    document.title = shownRef.current;
  }, [busy, failed, pending, title]);

  // On a slow load the page's own title arrives after ours and replaces it.
  // Stopped before the next page's title is written, hence the layout effect.
  useLayoutEffect(() => {
    const observer = new MutationObserver(() => {
      const shown = shownRef.current;

      // Writing the same title again would set this off forever.
      if (
        shown !== null &&
        shown !== document.title &&
        document.title === SITE_TITLE
      ) {
        document.title = shown;
      }
    });
    observer.observe(document.head, {
      characterData: true,
      childList: true,
      subtree: true,
    });
    return () => {
      observer.disconnect();
    };
  }, []);

  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.hidden) {
        return;
      }

      answeredRef.current = false;
      shownRef.current = titleRef.current;
      document.title = titleRef.current;
    };
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, []);
};
