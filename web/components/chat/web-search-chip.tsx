import { Globe } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { composerToggleClass } from '@/lib/composer-toggle';
import { useUiStore } from '@/lib/ui-store';
import { useT } from '@/lib/use-language';

// Off by default; the choice is remembered like the model and reasoning.
export const WebSearchChip = ({
  disabled,
  labelled,
}: {
  disabled: boolean;
  // Phones have room for the word only without the model menu.
  labelled: boolean;
}) => {
  const t = useT();

  const webSearch = useUiStore((s) => s.webSearch);
  const setWebSearch = useUiStore((s) => s.setWebSearch);

  return (
    <Button
      aria-label={t('composer.webSearchHint')}
      aria-pressed={webSearch}
      className={composerToggleClass(webSearch, labelled)}
      data-testid="composer-web-search"
      disabled={disabled}
      onClick={() => {
        setWebSearch(!webSearch);
      }}
      size="sm"
      title={t('composer.webSearchHint')}
      type="button"
      variant="ghost"
    >
      <Globe
        aria-hidden="true"
        className="size-3.5"
      />
      <span className={labelled ? undefined : 'hidden roomy:inline'}>
        {t('composer.webSearch')}
      </span>
    </Button>
  );
};
