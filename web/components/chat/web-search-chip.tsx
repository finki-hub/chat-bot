import { Globe } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { t } from '@/lib/i18n';
import { useUiStore } from '@/lib/ui-store';

// Off by default; the choice is remembered like the model and reasoning.
export const WebSearchChip = ({ disabled }: { disabled: boolean }) => {
  const webSearch = useUiStore((s) => s.webSearch);
  const setWebSearch = useUiStore((s) => s.setWebSearch);

  return (
    <Button
      aria-label={t('composer.webSearchHint')}
      aria-pressed={webSearch}
      className="min-h-11 min-w-11 w-fit shrink-0 gap-1.5 rounded-full px-0 text-xs font-medium sm:px-3 sm:pointer-fine:min-h-8"
      data-testid="composer-web-search"
      disabled={disabled}
      onClick={() => {
        setWebSearch(!webSearch);
      }}
      size="sm"
      title={t('composer.webSearchHint')}
      type="button"
      variant={webSearch ? 'default' : 'ghost'}
    >
      <Globe
        aria-hidden="true"
        className="size-3.5"
      />
      <span className="hidden roomy:inline">{t('composer.webSearch')}</span>
    </Button>
  );
};
