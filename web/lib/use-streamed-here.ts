import { useState } from 'react';

// Stays set once the answer streams here, so opening an old chat moves nothing.
export const useStreamedHere = (pending: boolean): boolean => {
  const [streamed, setStreamed] = useState(pending);

  if (pending && !streamed) {
    setStreamed(true);
  }

  return streamed;
};
