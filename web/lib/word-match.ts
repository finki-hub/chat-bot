export const WORD_CHAR = /[\p{Letter}\p{Number}]/u;

// A Turkish "İ" would turn into two characters, "i" and a dot.
export const lowerCase = (value: string): string =>
  value.replaceAll('İ', 'i').toLocaleLowerCase('mk');

// The first place the text contains the needle as a whole word, ignoring case,
// so room "203" is not found inside "1203".
export const wordIndex = (text: string, needle: string): number => {
  const haystack = lowerCase(text);
  const word = lowerCase(needle);

  if (word === '') {
    return -1;
  }

  for (
    let index = haystack.indexOf(word);
    index !== -1;
    index = haystack.indexOf(word, index + 1)
  ) {
    const before = haystack.charAt(index - 1);
    const after = haystack.charAt(index + word.length);

    if (
      (index === 0 || !WORD_CHAR.test(before)) &&
      (after === '' || !WORD_CHAR.test(after))
    ) {
      return index;
    }
  }

  return -1;
};

const WORD_END = String.raw`(?!\p{Letter})`;

// Finds any of the words or, unless `whole`, any word they start. For lists of
// words in several languages.
export const wordPattern = (words: readonly string[], whole = false): RegExp =>
  // eslint-disable-next-line security/detect-non-literal-regexp -- only lists written in the code.
  new RegExp(
    String.raw`(?<!\p{Letter})(?:${words.join('|')})${whole ? WORD_END : ''}`,
    'iu',
  );
