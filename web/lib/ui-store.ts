'use client';

import { create } from 'zustand';
import {
  createJSONStorage,
  persist,
  type StateStorage,
} from 'zustand/middleware';

export const DEFAULT_MODEL = 'gpt-6-luna';

const STORAGE_KEY = 'finkiHub.ui';
const STORAGE_VERSION = 2;

type PersistedUiState = Pick<
  UiState,
  | 'activeConversationId'
  | 'model'
  | 'reasoning'
  | 'resumableConversationId'
  | 'webSearch'
>;

const LEGACY_MODEL_MIGRATIONS = new Map([
  ['claude-fable-5-1', 'claude-fable-5-2'],
  ['claude-haiku-4-5', 'claude-haiku-5-5'],
  ['claude-opus-4-8', 'claude-opus-5-6'],
  ['claude-opus-5-5', 'claude-opus-5-6'],
  ['claude-sonnet-5', 'claude-sonnet-5-6'],
  ['claude-sonnet-5-5', 'claude-sonnet-5-6'],
  ['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite'],
  ['gemini-3.1-pro-preview', 'gemini-4-neon'],
  ['gemini-3.5-flash', 'gemini-helium'],
  ['gemini-3.8-flash', 'gemini-helium'],
  ['gpt-5.4', 'gpt-6.1-terra'],
  ['gpt-5.4-nano', 'gpt-6-luna'],
  ['gpt-5.5', 'gpt-6.2-sol'],
  ['gpt-5.6-luna', 'gpt-6-luna'],
  ['gpt-5.6-sol', 'gpt-6.2-sol'],
  ['gpt-5.6-terra', 'gpt-6.1-terra'],
  ['gpt-6-astra', 'gpt-6.3-astra'],
  ['gpt-6.1-sol', 'gpt-6.2-sol'],
  ['opencode-go:glm-5.3', 'opencode-go:glm-5.4'],
  ['opencode-go:kimi-k3', 'opencode-go:kimi-k3.1-pro'],
  ['opencode-go:minimax-m3', 'opencode-go:minimax-m4'],
  ['opencode-go:qwen3.8-max', 'opencode-go:qwen4-max'],
  [
    'openrouter:deepseek/deepseek-v4-flash',
    'openrouter:deepseek/deepseek-v4.1-flash-1214',
  ],
  [
    'openrouter:deepseek/deepseek-v4-flash-0731',
    'openrouter:deepseek/deepseek-v4.1-flash-1214',
  ],
  [
    'openrouter:deepseek/deepseek-v4.1-flash',
    'openrouter:deepseek/deepseek-v4.1-flash-1214',
  ],
  ['openrouter:minimax/minimax-m3', 'openrouter:minimax/minimax-m4'],
  ['openrouter:moonshotai/kimi-k3', 'openrouter:moonshotai/kimi-k3.1-pro'],
  ['openrouter:qwen/qwen3.8-27b', 'openrouter:qwen/qwen4-35b-a3b'],
  ['openrouter:qwen/qwen3.8-max', 'openrouter:qwen/qwen4-max'],
  ['openrouter:qwen/qwen3.8-max-0902', 'openrouter:qwen/qwen4-max'],
  ['openrouter:tencent/hy3', 'claude-sonnet-5-6'],
  ['openrouter:x-ai/grok-4.6', 'openrouter:x-ai/grok-4.7'],
  ['openrouter:z-ai/glm-5.3', 'openrouter:z-ai/glm-5.4'],
]);

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const persistedUiState = (value: unknown): Partial<PersistedUiState> => {
  if (!isRecord(value)) return {};
  const activeConversationId = value['activeConversationId'];
  const model = value['model'];
  const reasoning = value['reasoning'];
  const webSearch = value['webSearch'];
  const state: Partial<PersistedUiState> = {};
  if (
    activeConversationId === null ||
    typeof activeConversationId === 'string'
  ) {
    state.activeConversationId = activeConversationId;
  }
  if (typeof value['resumableConversationId'] === 'string') {
    state.resumableConversationId = value['resumableConversationId'];
  }
  if (typeof model === 'string') state.model = model;
  if (typeof reasoning === 'boolean') state.reasoning = reasoning;
  if (typeof webSearch === 'boolean') state.webSearch = webSearch;
  return state;
};

const migratePersistedUiState = (
  persisted: unknown,
  version: number,
): Partial<PersistedUiState> => {
  const state = persistedUiState(persisted);
  if (version >= STORAGE_VERSION || typeof state.model !== 'string')
    return state;
  return {
    ...state,
    model: LEGACY_MODEL_MIGRATIONS.get(state.model) ?? state.model,
  };
};

export type UiState = {
  activeConversationId: null | string;
  // Closes a conversation but keeps offering it on the welcome screen.
  leaveForNow: (id: string) => void;
  model: string;
  reasoning: boolean;
  resetModel: () => void;
  resumableConversationId: null | string;
  setActiveConversationId: (id: null | string) => void;
  setModel: (model: string) => void;
  setReasoning: (reasoning: boolean) => void;
  setSidebarOpen: (open: boolean) => void;
  setWebSearch: (webSearch: boolean) => void;
  sidebarOpen: boolean;
  toggleSidebar: () => void;
  webSearch: boolean;
};

// Read localStorage through a `typeof` guard so SSR (no `localStorage` global)
// and tests that stub it after import both behave correctly; the widened
// `| undefined` return keeps the optional chaining below meaningful.
const safeLocalStorage = (): Storage | undefined =>
  typeof localStorage === 'undefined' ? undefined : localStorage;

const lazyLocalStorage: StateStorage = {
  getItem: (name) => {
    try {
      return safeLocalStorage()?.getItem(name) ?? null;
    } catch {
      return null;
    }
  },
  removeItem: (name) => {
    try {
      safeLocalStorage()?.removeItem(name);
    } catch {
      // Persistence is best-effort; ignore storage failures.
    }
  },
  setItem: (name, value) => {
    try {
      safeLocalStorage()?.setItem(name, value);
    } catch {
      // Persistence is best-effort; ignore storage failures (e.g. quota).
    }
  },
};

export const useUiStore = create<UiState>()(
  persist(
    (set) => ({
      activeConversationId: null,
      leaveForNow: (id) => {
        set({ activeConversationId: null, resumableConversationId: id });
      },
      model: DEFAULT_MODEL,
      reasoning: false,
      resetModel: () => {
        set({ model: DEFAULT_MODEL });
      },
      resumableConversationId: null,
      setActiveConversationId: (id) => {
        set({ activeConversationId: id, resumableConversationId: null });
      },
      setModel: (model) => {
        set({ model });
      },
      setReasoning: (reasoning) => {
        set({ reasoning });
      },
      setSidebarOpen: (open) => {
        set({ sidebarOpen: open });
      },
      setWebSearch: (webSearch) => {
        set({ webSearch });
      },
      sidebarOpen: false,
      toggleSidebar: () => {
        set((s) => ({ sidebarOpen: !s.sidebarOpen }));
      },
      // Off by default: each web search is a paid request.
      webSearch: false,
    }),
    {
      merge: (persisted, current) => {
        const persistedState = persistedUiState(persisted);
        return {
          ...current,
          ...persistedState,
        };
      },
      migrate: migratePersistedUiState,
      name: STORAGE_KEY,
      // Only persist user-meaningful selections; sidebar open state stays
      // per-session so mobile/desktop layouts decide it on load.
      partialize: (state) => ({
        activeConversationId: state.activeConversationId,
        model: state.model,
        reasoning: state.reasoning,
        resumableConversationId: state.resumableConversationId,
        webSearch: state.webSearch,
      }),
      // Hydrate manually after mount (see Providers) to avoid SSR/client
      // markup mismatches from persisted values.
      skipHydration: true,
      storage: createJSONStorage(() => lazyLocalStorage),
      version: STORAGE_VERSION,
    },
  ),
);
