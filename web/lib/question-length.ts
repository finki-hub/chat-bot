import { MAX_QUESTION_CHARS } from '@/lib/api-types';
import { t } from '@/lib/i18n';

// What to tell the student when the question is too long to send, or null.
export const questionTooLong = (question: string): null | string =>
  question.length > MAX_QUESTION_CHARS
    ? `${t('composer.tooLong')} (${question.length}/${MAX_QUESTION_CHARS})`
    : null;
