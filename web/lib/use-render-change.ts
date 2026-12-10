import { useState } from 'react';

// Calls onChange while rendering whenever value changes, the first render included:
// React's way to adjust state to new props without an effect and an extra render.
export const useRenderChange = <T>(value: T, onChange: (value: T) => void) => {
  const [shown, setShown] = useState<null | { value: T }>(null);

  if (shown !== null && Object.is(shown.value, value)) {
    return;
  }

  setShown({ value });
  onChange(value);
};
