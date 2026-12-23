// A table of yearly numbers ("2025/2026 | 397") gets a bar beside each number, so
// the trend shows without a chart that repeats the table.

export const YEAR_BAR_TAG = 'year-bar';

const MIN_YEARS = 4;
const YEAR_RE = /^(?:19|20)\d{2}(?:\s*[/–-]\s*(?:\d{2}|\d{4}))?\s*\*?$/u;
// "273", "1.085", "7,45": the dot groups thousands, as answers write them. A
// comma before three digits could mean either, so it is not read.
const NUMBER_RE = /^(?:\d+|\d{1,3}(?:\.\d{3})+)(?:,\d{1,2})?\s*\*?$/u;

type MarkdownNode = {
  children?: MarkdownNode[];
  data?: { hName?: string; hProperties?: Record<string, string> };
  type: string;
  value?: string;
};

// Citation chips have no text, so they do not count.
const textOf = (node: MarkdownNode): string =>
  node.value ?? (node.children ?? []).map(textOf).join('');

const numberOf = (node: MarkdownNode): null | number => {
  const text = textOf(node).trim();

  // parseFloat stops at a trailing footnote mark.
  return NUMBER_RE.test(text)
    ? Number.parseFloat(text.replaceAll('.', '').replace(',', '.'))
    : null;
};

const addBars = (table: MarkdownNode): void => {
  const rows = (table.children ?? []).slice(1).map((row) => row.children ?? []);

  if (
    rows.length < MIN_YEARS ||
    rows.some(
      ([year, , ...rest]) =>
        !(
          year !== undefined &&
          rest.length === 0 &&
          YEAR_RE.test(textOf(year).trim())
        ),
    )
  ) {
    return;
  }

  const cells = rows.flatMap(([, cell]) => (cell === undefined ? [] : [cell]));
  const values = cells.map(numberOf);

  if (
    cells.length !== rows.length ||
    values.includes(null) ||
    // Years such as an accreditation's are not amounts.
    cells.every((cell) => YEAR_RE.test(textOf(cell).trim()))
  ) {
    return;
  }

  const max = Math.max(...values.map((value) => value ?? 0));

  if (max === 0) {
    return;
  }

  for (const [index, cell] of cells.entries()) {
    const share = ((values[index] ?? 0) / max) * 100;

    cell.children = [
      {
        children: cell.children ?? [],
        data: {
          hName: YEAR_BAR_TAG,
          hProperties: { dataShare: String(share) },
        },
        type: 'yearBar',
      },
    ];
  }
};

const transform = (node: MarkdownNode): void => {
  if (node.type === 'table') {
    addBars(node);
    return;
  }

  const children = node.children ?? [];

  for (const child of children) {
    transform(child);
  }
};

export const remarkYearBars = () => transform;
