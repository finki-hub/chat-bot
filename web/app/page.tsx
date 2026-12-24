import { redirect } from 'next/navigation';

import { auth, isAuthConfigured, isPlaywrightAuthBypassEnabled } from '@/auth';
import { ChatScreen } from '@/components/chat/chat-screen';
import {
  conversationIdFrom,
  conversationPath,
} from '@/lib/conversation-address';

type HomePageProps = {
  readonly searchParams: Promise<{ readonly c?: string | string[] }>;
};

export default async function HomePage({ searchParams }: HomePageProps) {
  if (isPlaywrightAuthBypassEnabled()) {
    return <ChatScreen />;
  }

  const session = isAuthConfigured() ? await auth() : null;

  if (session === null) {
    const { c } = await searchParams;
    const path = conversationPath(
      conversationIdFrom(typeof c === 'string' ? c : null),
    );
    redirect(`/signin?callbackUrl=${encodeURIComponent(path)}`);
  }

  return <ChatScreen />;
}
