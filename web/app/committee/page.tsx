import type { Metadata } from 'next';

import { CommitteePlanner } from '@/components/committee/committee-planner';
import { t } from '@/lib/i18n';
import { SITE_TITLE, socialMetadata } from '@/lib/site-metadata';

export const metadata: Metadata = {
  alternates: { canonical: '/committee' },
  description: t('committee.pageDescription'),
  ...socialMetadata({
    description: t('committee.pageDescription'),
    image: '/og-committee.png',
    path: '/committee',
    title: `${t('committee.pageTitle')} · ${SITE_TITLE}`,
  }),
  title: t('committee.pageTitle'),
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
