import { describe, expect, it } from 'vitest';

import { translators } from '@/lib/i18n';
import { starterQuestions, withOpening } from '@/lib/starter-questions';

describe('starter questions', () => {
  it.each([
    ['2026-12-19', 'Кои се условите за дипломирање?'],
    ['2026-12-20', 'Кога се следните колоквиуми и испити?'],
    ['2027-01-01', 'Кога се следните колоквиуми и испити?'],
    ['2027-02-12', 'Кога се следните колоквиуми и испити?'],
    ['2027-02-13', 'Како да сменам предмет што веќе\u{A0}го\u{A0}запишав?'],
    ['2027-04-15', 'Кои се условите за дипломирање?'],
    ['2027-06-10', 'Како се пријавува испит?'],
    ['2027-07-20', 'Кои се условите за дипломирање?'],
    ['2027-08-25', 'Како се пријавува испит?'],
    ['2027-10-05', 'Како се запишува семестар?'],
  ])('follows the time of the year on %s', (today, question) => {
    const questions = starterQuestions(today).map((key) => translators.mk(key));

    expect(questions).toHaveLength(4);
    expect(questions).toContain(question);
  });
});

const ROOM = 'Каде е просторијата ';

describe('question openings', () => {
  const openings = [ROOM, 'Кога има консултации '];

  it.each([
    ['', ROOM],
    ['315', `${ROOM}315`],
    ['Кога има консултации ', ROOM],
    ['Кога има консултации', ROOM],
    ['Кога има консултации Ристе', `${ROOM}Ристе`],
    [`${ROOM}Б2.2`, `${ROOM}Б2.2`],
  ])('keeps what was typed after an opening in "%s"', (text, expected) => {
    expect(withOpening(text, ROOM, openings)).toBe(expected);
  });
});
