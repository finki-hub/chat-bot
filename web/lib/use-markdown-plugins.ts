import type { PluginConfig } from 'streamdown';

import { cjk } from '@streamdown/cjk';
import { useEffect, useMemo, useState } from 'react';

import { fireAndForget } from '@/lib/async';

type LazyPlugins = Pick<PluginConfig, 'code' | 'math' | 'mermaid'>;

// Large libraries that few answers need. Without one its part shows as plain text.
const LAZY_PLUGINS: ReadonlyArray<{
  load: () => Promise<LazyPlugins>;
  name: keyof LazyPlugins;
  needed: RegExp;
}> = [
  {
    load: async () => {
      const { code } = await import('@streamdown/code');
      return { code };
    },
    name: 'code',
    needed: /```|~~~/u,
  },
  {
    load: async () => {
      const { math } = await import('@streamdown/math');
      return { math };
    },
    name: 'math',
    needed: /\$\$/u,
  },
  {
    load: async () => {
      const { mermaid } = await import('@streamdown/mermaid');
      return { mermaid };
    },
    name: 'mermaid',
    needed: /(?:```|~~~)\s*mermaid/u,
  },
];

let loaded: LazyPlugins = {};

// The Markdown plugins for a text, loading the large ones when it needs them.
export const useMarkdownPlugins = (text: string): PluginConfig => {
  const [available, setAvailable] = useState(loaded);
  const missing = LAZY_PLUGINS.filter(
    ({ name, needed }) => available[name] === undefined && needed.test(text),
  )
    .map(({ name }) => name)
    .join(' ');

  useEffect(() => {
    if (missing === '') {
      return;
    }

    let mounted = true;

    const loadMissing = async (): Promise<void> => {
      const plugins = await Promise.all(
        LAZY_PLUGINS.filter(({ name }) => missing.split(' ').includes(name)).map(
          async ({ load }) => load(),
        ),
      );
      loaded = Object.assign({}, loaded, ...plugins) as LazyPlugins;

      if (mounted) {
        setAvailable(loaded);
      }
    };

    fireAndForget(loadMissing());

    return () => {
      mounted = false;
    };
  }, [missing]);

  return useMemo(() => ({ cjk, ...available }), [available]);
};
