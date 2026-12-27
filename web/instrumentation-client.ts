// The app uses iterator helpers, which Safari before 18.4 lacks. This file runs
// before the rest of the app.
import 'core-js/stable/iterator';

import { startAnalytics } from '@/lib/analytics';
import { SHARED_CONVERSATION_PATH_PREFIX } from '@/lib/shared-conversation-path';

const key = process.env['NEXT_PUBLIC_POSTHOG_KEY'];

if (
  key !== undefined &&
  key.length > 0 &&
  !location.pathname.startsWith(SHARED_CONVERSATION_PATH_PREFIX)
) {
  startAnalytics(key);
}
