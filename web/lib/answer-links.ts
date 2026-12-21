const LINK_RE = /https?:\/\/[^\s<>()[\]"'`*“”„«»]+/gu;
const TRAILING_PUNCTUATION = new Set(['!', ',', '.', ':', ';', '?', '_']);

const withoutTrailingPunctuation = (url: string): string => {
  let end = url.length;
  while (end > 0 && TRAILING_PUNCTUATION.has(url.charAt(end - 1))) {
    end -= 1;
  }
  return url.slice(0, end);
};

// One address however it is written: encoded or not, with or without a
// closing slash.
export const normalizeLink = (url: string): string => {
  const trimmed = withoutTrailingPunctuation(url);
  try {
    const href = decodeURI(new URL(trimmed).href);
    return href.endsWith('/') ? href.slice(0, -1) : href;
  } catch {
    return trimmed;
  }
};

// The links in an answer, so the cards under it can leave them out.
export const linksIn = (answer: string): ReadonlySet<string> =>
  new Set(answer.matchAll(LINK_RE).map((match) => normalizeLink(match[0])));
