const PARAMETER = 'c';
const CONVERSATION_ID = /^[\w-]{1,64}$/u;

export const conversationPath = (id: null | string): string =>
  id === null ? '/' : `/?${PARAMETER}=${encodeURIComponent(id)}`;

export const conversationIdFrom = (
  value: null | string | undefined,
): null | string =>
  typeof value === 'string' && CONVERSATION_ID.test(value) ? value : null;

export const addressedConversationId = (): null | string =>
  conversationIdFrom(new URLSearchParams(location.search).get(PARAMETER));

// `push` adds a step the Back button returns from; `replace` fits a change that
// Back should not undo, such as leaving a deleted conversation.
export const writeConversationAddress = (
  id: null | string,
  mode: 'push' | 'replace',
): void => {
  const path = conversationPath(id);
  if (`${location.pathname}${location.search}` === path) {
    return;
  }
  if (mode === 'push') {
    history.pushState(null, '', path);
  } else {
    history.replaceState(null, '', path);
  }
};
