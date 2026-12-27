import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { useUiStore } from '@/lib/ui-store';
import { useStoredSettings } from '@/lib/use-stored-settings';

describe('useStoredSettings', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('is ready once the saved settings are read', async () => {
    vi.spyOn(useUiStore.persist, 'hasHydrated').mockReturnValue(false);
    const { promise, resolve } = Promise.withResolvers<undefined>();
    vi.spyOn(useUiStore.persist, 'rehydrate').mockReturnValue(promise);
    const { result } = renderHook(() => useStoredSettings());

    expect(result.current).toBe(false);

    act(() => {
      resolve(undefined);
    });

    await waitFor(() => {
      expect(result.current).toBe(true);
    });
  });

  it('is ready even when the saved settings cannot be read', async () => {
    vi.stubGlobal('reportError', vi.fn<(error: unknown) => void>());
    vi.spyOn(useUiStore.persist, 'hasHydrated').mockReturnValue(false);
    vi.spyOn(useUiStore.persist, 'rehydrate').mockRejectedValue(
      new Error('corrupt storage'),
    );
    const { result } = renderHook(() => useStoredSettings());

    await waitFor(() => {
      expect(result.current).toBe(true);
    });
  });
});
