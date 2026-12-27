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
      // Without its styles a formula shows twice.
      const [{ math }] = await Promise.all([
        import('@streamdown/math'),
        import('katex/dist/katex.min.css'),
      ]);
      return { math };
    },
    name: 'math',
    needed: /\$\$|(?:```|~~~)\s*math/u,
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

// Shared by all answers, so a library is asked for once per visit.
const loaded = new Map<keyof LazyPlugins, LazyPlugins>();

const loadPlugins = async (names: readonly string[]): Promise<void> => {
  await Promise.all(
    LAZY_PLUGINS.filter(({ name }) => names.includes(name)).map(
      async ({ load, name }) => {
        try {
          loaded.set(name, await load());
        } catch (error: unknown) {
          // The others still apply; this part stays plain text.
          reportError(error);
        }
      },
    ),
  );
};

const loadedPlugins = (): LazyPlugins =>
  Object.assign({}, ...loaded.values()) as LazyPlugins;

// The Markdown plugins for a text, loading the large ones when it needs them.
export const useMarkdownPlugins = (text: string): PluginConfig => {
  const [available, setAvailable] = useState(loadedPlugins);
  const missing = LAZY_PLUGINS.filter(
    ({ name, needed }) => available[name] === undefined && needed.test(text),
  )
    .map(({ name }) => name)
    .join(' ');

  useEffect(() => {
    let mounted = true;

    const loadMissing = async (): Promise<void> => {
      await loadPlugins(missing.split(' '));

      if (mounted) {
        setAvailable(loadedPlugins());
      }
    };

    if (missing !== '') {
      fireAndForget(loadMissing());
    }

    return () => {
      mounted = false;
    };
  }, [missing]);

  return useMemo(() => ({ cjk, ...available }), [available]);
};
