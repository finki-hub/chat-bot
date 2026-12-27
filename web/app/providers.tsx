'use client';

import {
  QueryClient,
  QueryClientProvider,
  useQueryClient,
} from '@tanstack/react-query';
import { SessionProvider, useSession } from 'next-auth/react';
import { type ReactNode, useEffect, useRef, useState } from 'react';

import type { Language } from '@/lib/i18n';

import { LanguageProvider } from '@/components/shell/language-provider';
import { TooltipProvider } from '@/components/ui/tooltip';
import { useUiStore } from '@/lib/ui-store';
import { CREDENTIALS_QUERY_KEY } from '@/lib/use-credentials';
import { getModelsSessionKey, MODELS_QUERY_KEY } from '@/lib/use-models';

export type ProvidersProps = {
  children: ReactNode;
  language: Language;
};

const SessionScopedModelCache = () => {
  const queryClient = useQueryClient();
  const { data: session, status } = useSession();
  const sessionKey = getModelsSessionKey(status, session);
  const previousSessionKeyRef = useRef<null | string>(null);

  useEffect(() => {
    if (status === 'loading') {
      return;
    }
    const previous = previousSessionKeyRef.current;
    if (previous !== null && previous !== sessionKey) {
      queryClient.removeQueries({
        predicate: (query) =>
          (query.queryKey[0] === MODELS_QUERY_KEY[0] ||
            query.queryKey[0] === CREDENTIALS_QUERY_KEY[0]) &&
          query.queryKey[1] !== sessionKey,
      });
      // Saving the reset would overwrite settings that no page has read yet.
      if (!useUiStore.persist.hasHydrated()) {
        void useUiStore.persist.rehydrate();
      }
      useUiStore.getState().resetModel();
    }
    previousSessionKeyRef.current = sessionKey;
  }, [queryClient, sessionKey, status]);

  return null;
};

export const Providers = ({ children, language }: ProvidersProps) => {
  const [queryClient] = useState(() => new QueryClient());

  return (
    <SessionProvider>
      <QueryClientProvider client={queryClient}>
        <SessionScopedModelCache />
        <LanguageProvider language={language}>
          <TooltipProvider>{children}</TooltipProvider>
        </LanguageProvider>
      </QueryClientProvider>
    </SessionProvider>
  );
};

export default Providers;
