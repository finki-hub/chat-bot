import type { TKey } from '@/lib/i18n';

// The questions on the start screen, following what students are doing that
// time of the year.

const USUAL = [
  'starter.graduation',
  'starter.credits',
  'starter.attempts',
  'starter.mentor',
] as const;

const EXAMS = [
  'starter.exams',
  'starter.examApplication',
  'starter.attempts',
  'starter.graduation',
] as const;

const ENROLLMENT = [
  'starter.enroll',
  'starter.credits',
  'starter.changeCourse',
  'starter.graduation',
] as const;

// Questions about one course, person or room: the start is written into the
// message field and the student adds the name.
export const STARTER_TOPICS = [
  {
    key: 'course',
    label: 'topic.course',
    opening: 'topic.courseOpening',
  },
  {
    key: 'exams',
    label: 'topic.exams',
    opening: 'topic.examsOpening',
  },
  {
    key: 'consultations',
    label: 'topic.consultations',
    opening: 'topic.consultationsOpening',
  },
  {
    key: 'room',
    label: 'topic.room',
    opening: 'topic.roomOpening',
  },
] as const;

// Puts `opening` before the text, in place of another opening picked earlier.
export const withOpening = (
  text: string,
  opening: string,
  openings: readonly string[],
): string => {
  const former = openings.find((other) => text.startsWith(other.trimEnd()));

  return opening + text.slice(former?.trimEnd().length ?? 0).trimStart();
};

type Period = {
  from: string;
  questions: readonly TKey[];
  to: string;
};

// Days as MM-DD. The sessions move by some days each year, so each period
// starts weeks early.
const PERIODS: readonly Period[] = [
  { from: '01-01', questions: EXAMS, to: '02-12' },
  { from: '02-13', questions: ENROLLMENT, to: '03-10' },
  { from: '05-20', questions: EXAMS, to: '07-05' },
  { from: '08-15', questions: EXAMS, to: '09-14' },
  { from: '09-15', questions: ENROLLMENT, to: '10-31' },
  { from: '12-20', questions: EXAMS, to: '12-31' },
];

// `today` is YYYY-MM-DD.
export const starterQuestions = (today: string): readonly TKey[] => {
  const day = today.slice(5);

  return (
    PERIODS.find(({ from, to }) => day >= from && day <= to)?.questions ?? USUAL
  );
};
