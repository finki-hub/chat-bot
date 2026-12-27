import type { Metadata } from 'next';

import Link from 'next/link';
import { redirect } from 'next/navigation';

import { ProviderButtons } from '@/app/signin/provider-buttons';
import { auth, isAuthConfigured, providerMap } from '@/auth';
import { ChatShowcase } from '@/components/auth/chat-showcase';
import { LanguageMenu } from '@/components/shell/language-menu';
import { getSafeCallbackUrl } from '@/lib/callback-url';
import { getT } from '@/lib/server-language';

// The public landing page: anyone signed out arrives here from the home page.
export const metadata: Metadata = {
  alternates: { canonical: '/signin' },
};

type SignInPageProps = {
  readonly searchParams: Promise<{
    readonly callbackUrl?: string;
    readonly error?: string;
  }>;
};

const SignInPage = async ({ searchParams }: SignInPageProps) => {
  const t = await getT();

  const [{ callbackUrl, error }, session] = await Promise.all([
    searchParams,
    isAuthConfigured() ? auth() : null,
  ]);
  const safeCallbackUrl = getSafeCallbackUrl(callbackUrl);

  if (session !== null) {
    redirect(safeCallbackUrl);
  }

  return (
    <main
      className="bg-background text-foreground"
      id="main-content"
      tabIndex={-1}
    >
      <div className="mx-auto flex w-full max-w-6xl px-6 pt-[max(2.5rem,env(safe-area-inset-top))] pb-[max(2.5rem,env(safe-area-inset-bottom))] lg:min-h-dvh lg:items-center lg:px-8 sideways:pt-[max(1rem,env(safe-area-inset-top))]">
        <div className="grid w-full gap-10 lg:grid-cols-[0.95fr_1.05fr] lg:gap-16">
          <section className="space-y-8 sideways:space-y-4 motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-bottom-2 motion-safe:duration-500 motion-safe:fill-mode-both">
            <div className="flex items-center justify-between gap-3">
              <a
                className="flex w-fit items-center gap-3"
                href="https://finki-hub.com"
              >
                <img
                  alt=""
                  aria-hidden="true"
                  className="h-10 w-10 object-contain"
                  height={40}
                  src="/logo.png"
                  width={40}
                />
                <span className="text-lg font-bold tracking-tight">
                  {t('app.title')}
                </span>
              </a>
              <LanguageMenu />
            </div>

            <div className="max-w-xl space-y-4 sideways:space-y-1">
              <h1 className="text-balance text-4xl font-bold tracking-tight sm:text-5xl sideways:text-3xl">
                {t('signIn.title')}
              </h1>
              <p className="text-pretty text-base leading-7 text-muted-foreground sm:text-lg sm:leading-8">
                {t('signIn.description')}
              </p>
            </div>

            <div className="max-w-sm space-y-3">
              {error === undefined ? null : (
                <p
                  className="rounded-xl border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-destructive"
                  role="alert"
                >
                  {t('signIn.failed')}
                </p>
              )}

              {providerMap.length === 0 ? (
                <p className="rounded-xl border border-border bg-muted/60 px-4 py-3 text-sm text-muted-foreground">
                  {t('signIn.unavailable')}
                </p>
              ) : (
                <ProviderButtons
                  callbackUrl={safeCallbackUrl}
                  providers={providerMap}
                />
              )}

              <div className="border-t border-border/60 pt-3">
                <p className="text-pretty text-sm text-muted-foreground">
                  {t('committee.signInDescription')}{' '}
                  <Link
                    className="font-medium text-primary underline-offset-2 hover:underline"
                    href="/committee"
                  >
                    {t('committee.open')}
                  </Link>
                </p>
              </div>
            </div>
          </section>

          <section className="relative motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-bottom-2 motion-safe:duration-500 motion-safe:fill-mode-both stagger-1 lg:self-stretch">
            <div className="h-[26rem] lg:absolute lg:inset-0 lg:h-full">
              <ChatShowcase />
            </div>
          </section>
        </div>
      </div>
    </main>
  );
};

export default SignInPage;
