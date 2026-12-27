import type { TKey } from '@/lib/i18n';

// The questions on the start screen, following what students are doing that
// time of the year.

const USUAL = [
  'starter.credits',
  'starter.tuition',
  'starter.attempts',
  'starter.graduation',
] as const;

const EXAMS = [
  'starter.nextSession',
  'starter.examApplication',
  'starter.room',
  'starter.attempts',
] as const;

const ENROLLMENT = [
  'starter.enroll',
  'starter.credits',
  'starter.tuition',
  'starter.changeCourse',
] as const;

// What else the chat can look up, whatever the time of the year. A weekday
// keeps the answer useful on weekends too.
// The third one is cut off at the edge of a phone, which shows the row slides.
export const STARTER_TOPICS = [
  {
    key: 'consultations',
    label: 'topic.consultations',
    question: 'topic.consultationsQuestion',
  },
  {
    key: 'payments',
    label: 'topic.payments',
    question: 'topic.paymentsQuestion',
  },
  {
    key: 'rooms',
    label: 'topic.rooms',
    question: 'topic.roomsQuestion',
  },
  {
    key: 'recordings',
    label: 'topic.recordings',
    question: 'topic.recordingsQuestion',
  },
  {
    key: 'internships',
    label: 'topic.internships',
    question: 'topic.internshipsQuestion',
  },
  {
    key: 'theses',
    label: 'topic.theses',
    question: 'topic.thesesQuestion',
  },
] as const;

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
