import { MAX_CHARS_PER_TURN } from '@/lib/api-types';

export const questionTooLong = (question: string): boolean =>
  question.length > MAX_CHARS_PER_TURN;
