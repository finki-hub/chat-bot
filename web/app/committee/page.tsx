import type { Metadata } from 'next';

import { CommitteePlanner } from '@/components/committee/committee-planner';
import { getT } from '@/lib/server-language';
import { socialMetadata } from '@/lib/site-metadata';

export const generateMetadata = async (): Promise<Metadata> => {
  const t = await getT();

  return {
    alternates: { canonical: '/committee' },
    description: t('committee.pageDescription'),
    ...socialMetadata({
      description: t('committee.pageDescription'),
      image: '/og-committee.png',
      path: '/committee',
      t,
      title: `${t('committee.pageTitle')} · ${t('app.pageTitle')}`,
    }),
    title: t('committee.pageTitle'),
  };
};

export default function CommitteePage() {
  return (
    <main
      className="min-h-dvh bg-background text-foreground"
      id="main-content"
      tabIndex={-1}
    >
      <CommitteePlanner />
    </main>
  );
}
