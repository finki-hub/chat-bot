import { MAX_CHARS_PER_TURN } from '@/lib/api-types';
import { t } from '@/lib/i18n';
import { questionTooLong } from '@/lib/question-length';

// Why the question cannot be sent, while it is too long.
export const LengthNotice = ({ question }: { question: string }) =>
  questionTooLong(question) ? (
    <p
      className="px-4 py-1 sideways:pt-2 text-xs text-destructive"
      data-composer-note
    >
      <span role="alert">{t('composer.tooLong')}</span>
      {/* Outside the alert, so typing does not announce every new count. */}
      {` (${question.length}/${MAX_CHARS_PER_TURN})`}
    </p>
  ) : null;
