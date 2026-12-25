import type { RetrievedSource } from '@/lib/api-types';

// A run of `[N]` markers, e.g. "[2]" or "[1][3]". Only text nodes are scanned,
// so code spans, code blocks and link labels keep their brackets.
const CITATION_RUN_RE = /(?:\[\d{1,3}\])+/gu;
const CITATION_NUMBER_RE = /\d+/gu;

export const CITATION_TAG = 'cite-ref';

type MarkdownNode = {
  children?: MarkdownNode[];
  data?: { hName?: string; hProperties?: Record<string, string> };
  type: string;
  value?: string;
};

const citationNode = (ref: string): MarkdownNode => ({
  // A void element: the chip renders the number itself.
  children: [],
  data: { hName: CITATION_TAG, hProperties: { dataRef: ref } },
  type: 'citation',
});

const splitText = (value: string): MarkdownNode[] | null => {
  const parts: MarkdownNode[] = [];
  let last = 0;

  for (const match of value.matchAll(CITATION_RUN_RE)) {
    const start = match.index;

    if (start > last) {
      parts.push({ type: 'text', value: value.slice(last, start) });
    }

    const refs = match[0].matchAll(CITATION_NUMBER_RE);

    for (const [ref] of refs) {
      parts.push(citationNode(ref));
    }

    last = start + match[0].length;
  }

  if (parts.length === 0) {
    return null;
  }

  if (last < value.length) {
    parts.push({ type: 'text', value: value.slice(last) });
  }

  return parts;
};

const SKIPPED = new Set(['code', 'inlineCode', 'link', 'linkReference']);

const citationsIn = (node: MarkdownNode): MarkdownNode[] =>
  node.type === 'citation'
    ? [node]
    : (node.children ?? []).flatMap(citationsIn);

// Answers sometimes cite after a row's last cell ("| 998 | [1] |"). A cell
// past the header's is never drawn, so its citations move into the last one.
const keepRowCitations = (table: MarkdownNode): void => {
  const [header, ...rows] = table.children ?? [];
  const columns = header?.children?.length ?? 0;

  for (const row of rows) {
    const cells = row.children ?? [];
    const last = cells[columns - 1];
    const extra = cells.slice(columns).flatMap(citationsIn);

    if (last === undefined || extra.length === 0) {
      continue;
    }

    last.children = [
      ...(last.children ?? []),
      { type: 'text', value: ' ' },
      ...extra,
    ];
    row.children = cells.slice(0, columns);
  }
};

const transform = (node: MarkdownNode): void => {
  if (node.children === undefined || SKIPPED.has(node.type)) {
    return;
  }

  node.children = node.children.flatMap((child) => {
    if (child.type === 'text' && typeof child.value === 'string') {
      return splitText(child.value) ?? [child];
    }

    transform(child);
    return [child];
  });

  if (node.type === 'table') {
    keepRowCitations(node);
  }
};

export const remarkCitations = () => transform;

type CitationRun = {
  nodes: MarkdownNode[];
  parent: MarkdownNode;
  refs: string;
};

// The runs of a paragraph in reading order, those inside bold text included.
const citationRuns = (parent: MarkdownNode): CitationRun[] => {
  const runs: CitationRun[] = [];
  let open: CitationRun | undefined;

  const children = parent.children ?? [];

  for (const child of children) {
    if (child.type === 'citation') {
      if (open === undefined) {
        open = { nodes: [], parent, refs: '' };
        runs.push(open);
      }

      open.nodes.push(child);
      open.refs += `[${child.data?.hProperties?.['dataRef'] ?? ''}]`;
    } else {
      open = undefined;
      runs.push(...citationRuns(child));
    }
  }

  return runs;
};

const ENDS_WORD = /^[\s\p{Punctuation}]/u;

// The run stays in the tree, so its neighbours are not rebuilt; the chip hides
// itself, or writes the numbers of an answer whose sources carry none.
const markRepeated = ({ nodes, parent }: CitationRun): void => {
  const children = parent.children ?? [];
  const [first] = nodes;
  const start = first === undefined ? -1 : children.indexOf(first);
  const before = children[start - 1];
  const after = children[start + nodes.length];
  // "факултетот [1], а" must not become "факултетот , а".
  const spaced =
    before?.value?.endsWith(' ') === true &&
    (after === undefined || ENDS_WORD.test(after.value ?? ''));

  if (spaced) {
    before.value = before.value?.trimEnd() ?? '';
  }

  for (const node of nodes) {
    node.data = {
      ...node.data,
      hProperties: {
        ...node.data?.hProperties,
        dataRepeated: spaced && node === first ? 'spaced' : 'true',
      },
    };
  }
};

// "A [1]. B [1]." cites the same source twice in a row: the last one in the
// paragraph covers both.
const markRepeats = (node: MarkdownNode): void => {
  if (node.type !== 'paragraph') {
    const children = node.children ?? [];

    for (const child of children) {
      markRepeats(child);
    }
    return;
  }

  const runs = citationRuns(node);

  for (const [index, run] of runs.entries()) {
    if (run.refs === runs[index + 1]?.refs) {
      markRepeated(run);
    }
  }
};

// Runs after `remarkCitations`.
export const remarkRepeatedCitations = () => markRepeats;

// The source card a citation number points at: the first source carrying it.
export const sourceForRef = (
  sources: readonly RetrievedSource[],
  ref: number,
): RetrievedSource | undefined => sources.find((source) => source.ref === ref);

// Numbers a group of sources answers to (a document's chunks share one).
export const groupRef = (
  sources: readonly RetrievedSource[],
): number | undefined =>
  sources.find((source) => source.ref !== undefined)?.ref;

// Fenced blocks and inline code keep their brackets when numbering.
const CODE_RE = /```[\s\S]*?(?:```|$)|`[^`\n]*`/gu;

const outsideCode = (text: string): string[] => text.split(CODE_RE);

// Retrieval numbers become reading order: the first source the answer cites is
// 1, the next 2, and the sources it never cites follow in their old order.
export const citationNumbering = (
  text: string,
  sources: readonly RetrievedSource[],
): ReadonlyMap<number, number> => {
  const known = new Set(
    sources.map((source) => source.ref).filter((ref) => ref !== undefined),
  );
  const order = new Map<number, number>();
  const assign = (ref: number) => {
    if (known.has(ref) && !order.has(ref)) {
      order.set(ref, order.size + 1);
    }
  };

  const cited = outsideCode(text)
    .flatMap((chunk) => chunk.match(CITATION_RUN_RE) ?? [])
    .flatMap((run) => run.match(CITATION_NUMBER_RE) ?? []);

  for (const ref of cited) {
    assign(Number(ref));
  }

  const uncited = [...known].toSorted((a, b) => a - b);

  for (const ref of uncited) {
    assign(ref);
  }

  return order;
};

export const renumberSources = (
  sources: readonly RetrievedSource[],
  numbering: ReadonlyMap<number, number>,
): RetrievedSource[] =>
  sources.map((source) =>
    source.ref === undefined
      ? source
      : { ...source, ref: numbering.get(source.ref) ?? source.ref },
  );

// The copied answer cites the same numbers the reader saw; numbers no source
// carries are dropped, as the chips drop them.
export const renumberText = (
  text: string,
  numbering: ReadonlyMap<number, number>,
): string => {
  if (numbering.size === 0) {
    return text;
  }

  const code = text.match(CODE_RE) ?? [];

  return outsideCode(text)
    .map((chunk, index) => {
      const renumbered = chunk.replaceAll(CITATION_RUN_RE, (run) =>
        (run.match(CITATION_NUMBER_RE) ?? [])
          .map((ref) => numbering.get(Number(ref)))
          .filter((ref) => ref !== undefined)
          .map((ref) => `[${ref}]`)
          .join(''),
      );

      return `${renumbered}${code[index] ?? ''}`;
    })
    .join('');
};
