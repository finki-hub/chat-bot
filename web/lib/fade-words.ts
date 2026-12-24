type MarkdownNode = {
  children?: MarkdownNode[];
  data?: { hName: string };
  type: string;
  value?: string;
};

export const FADE_WORD_TAG = 'fade-word';

// Between a word, its space included, and the next.
const WORD_START = /(?<=\s)(?=\S)/u;

const wordNode = (value: string): MarkdownNode => ({
  children: [{ type: 'text', value }],
  data: { hName: FADE_WORD_TAG },
  type: 'fadeWord',
});

const transform = (node: MarkdownNode): void => {
  node.children = node.children?.flatMap((child) => {
    if (child.type === 'text' && child.value !== undefined) {
      return child.value.split(WORD_START).map(wordNode);
    }

    transform(child);
    return [child];
  });
};

// Puts each word in its own element, which the stylesheet fades in when it
// appears; the words already there keep theirs and stay still.
export const remarkFadeWords = () => transform;
