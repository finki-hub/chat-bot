import {
  AuthenticationRequiredError,
  getAuthenticatedChatUserId,
} from '@/lib/authenticated-chat-user';
import {
  ChatStateRequestError,
  createChatStateClient,
} from '@/lib/chat-state-client';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

type RouteContext = {
  readonly params: Promise<{ readonly id: string }>;
};

const empty = (status: number): Response => new Response(null, { status });

const parsePinned = async (request: Request): Promise<boolean | null> => {
  try {
    const body: unknown = await request.json();
    return typeof body === 'object' &&
      body !== null &&
      'pinned' in body &&
      typeof body.pinned === 'boolean'
      ? body.pinned
      : null;
  } catch (error) {
    if (error instanceof SyntaxError) {
      return null;
    }
    throw error;
  }
};

export const PUT = async (
  request: Request,
  { params }: RouteContext,
): Promise<Response> => {
  const pinned = await parsePinned(request);
  if (pinned === null) {
    return empty(400);
  }

  const { id: conversationId } = await params;

  try {
    const userId = await getAuthenticatedChatUserId();
    await createChatStateClient().pinConversation({
      conversationId,
      pinned,
      userId,
    });

    return empty(204);
  } catch (error) {
    if (error instanceof AuthenticationRequiredError) {
      return empty(401);
    }
    if (error instanceof ChatStateRequestError) {
      return empty(error.status);
    }

    throw error;
  }
};
