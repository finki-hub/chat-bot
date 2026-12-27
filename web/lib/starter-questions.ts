// The questions on the start screen, following what students are doing that
// time of the year.

const USUAL = [
  'Колку кредити ми требаат за\u{A0}да\u{A0}се\u{A0}запишам во наредна година?',
  'Колку изнесува школарината за\u{A0}една\u{A0}учебна\u{A0}година?',
  'Колку пати можам да полагам еден испит?',
  'Кои се условите за дипломирање?',
] as const;

const EXAMS = [
  'Кога е следната испитна сесија?',
  'Како се пријавува испит?',
  'Каде е просторијата 315?',
  'Колку пати можам да полагам еден испит?',
] as const;

const ENROLLMENT = [
  'Како се запишува семестар?',
  'Колку кредити ми требаат за\u{A0}да\u{A0}се\u{A0}запишам во наредна година?',
  'Колку изнесува школарината за\u{A0}една\u{A0}учебна\u{A0}година?',
  'Како да сменам предмет што веќе\u{A0}го\u{A0}запишав?',
] as const;

// What else the chat can look up, whatever the time of the year. A weekday
// keeps the answer useful on weekends too.
// The third one is cut off at the edge of a phone, which shows the row slides.
export const STARTER_TOPICS = [
  {
    key: 'consultations',
    label: 'Консултации',
    question: 'Кои професори имаат консултации во понеделник?',
  },
  {
    key: 'payments',
    label: 'Плаќање',
    question: 'Како да платам семестар?',
  },
  {
    key: 'rooms',
    label: 'Слободни лаборатории',
    question: 'Кои лаборатории се слободни во понеделник?',
  },
  {
    key: 'recordings',
    label: 'Снимени предавања',
    question: 'За кои предмети има снимени предавања?',
  },
  {
    key: 'internships',
    label: 'Пракса',
    question: 'Кои компании нудат пракса?',
  },
  {
    key: 'theses',
    label: 'Ментори за дипломска',
    question: 'Кои професори најчесто се ментори за дипломска?',
  },
] as const;

type Period = {
  from: string;
  questions: readonly string[];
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
export const starterQuestions = (today: string): readonly string[] => {
  const day = today.slice(5);

  return (
    PERIODS.find(({ from, to }) => day >= from && day <= to)?.questions ?? USUAL
  );
};
