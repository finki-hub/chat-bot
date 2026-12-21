'use client';

import { createContext, useContext } from 'react';

import { normalizeLink } from '@/lib/answer-links';

// What the answer above the cards already says, so a card does not repeat it.
export type AnswerFacts = { answer: string; links: ReadonlySet<string> };

export const AnswerContext = createContext<AnswerFacts>({
  answer: '',
  links: new Set(),
});
AnswerContext.displayName = 'AnswerContext';

export const useAnswer = (): AnswerFacts => useContext(AnswerContext);

export const useInAnswer = (): ((href: string) => boolean) => {
  const { links } = useAnswer();
  return (href) => links.has(normalizeLink(href));
};
