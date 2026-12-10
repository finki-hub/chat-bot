export class ResizeObserverStub {
  callbacks: ResizeObserverCallback[] = [];

  constructor(callback: ResizeObserverCallback) {
    this.callbacks.push(callback);
  }

  disconnect(): void {
    this.callbacks = [];
  }

  observe(): void {
    this.callbacks.at(0);
  }

  unobserve(): void {
    this.callbacks.at(0);
  }
}

export const createMemoryStorage = (): Storage => {
  const store = new Map<string, string>();

  return {
    clear: () => {
      store.clear();
    },
    getItem: (key) => store.get(key) ?? null,
    key: (index) => store.keys().toArray()[index] ?? null,
    get length() {
      return store.size;
    },
    removeItem: (key) => {
      store.delete(key);
    },
    setItem: (key, value) => {
      store.set(key, value);
    },
  };
};

// The legacy addListener/removeListener are left out: the app only uses addEventListener.
export const createMediaQueryList = (
  matches: boolean,
  media = '',
): MediaQueryList => {
  const target = new EventTarget();
  const list: Omit<MediaQueryList, 'addListener' | 'removeListener'> = {
    addEventListener: target.addEventListener.bind(target),
    dispatchEvent: target.dispatchEvent.bind(target),
    matches,
    media,
    onchange: null,
    removeEventListener: target.removeEventListener.bind(target),
  };

  return list as MediaQueryList;
};
