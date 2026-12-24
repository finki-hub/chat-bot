type StorageName = 'localStorage' | 'sessionStorage';

// Storage can be missing or refuse access; what is kept there is a convenience.
export const readStored = (name: StorageName, key: string): null | string => {
  try {
    return globalThis[name].getItem(key);
  } catch {
    return null;
  }
};

export const writeStored = (
  name: StorageName,
  key: string,
  value: null | string,
): void => {
  try {
    if (value === null) {
      globalThis[name].removeItem(key);
    } else {
      globalThis[name].setItem(key, value);
    }
  } catch {
    // Best effort.
  }
};
