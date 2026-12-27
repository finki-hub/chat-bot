import { Clock3, X } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { useT } from '@/lib/use-language';

// The question in the box goes out by itself once the answer is finished.
export const QueuedNotice = ({ onCancel }: { onCancel: () => void }) => {
  const t = useT();

  return (
    <div
      className="flex items-center gap-1.5 pr-2 pl-4 sideways:pt-1 text-xs text-muted-foreground"
      data-composer-note
      data-testid="question-queued"
    >
      <Clock3
        aria-hidden="true"
        className="size-3.5 shrink-0"
      />
      <span aria-hidden="true">{t('composer.queued')}</span>
      <Button
        aria-label={t('composer.queuedCancel')}
        className="size-11 rounded-full sm:pointer-fine:size-7"
        onClick={onCancel}
        size="icon"
        title={t('composer.queuedCancel')}
        type="button"
        variant="ghost"
      >
        <X
          aria-hidden="true"
          className="size-3.5"
        />
      </Button>
    </div>
  );
};
