import type { MaybeAsyncAction } from '@/lib/action-result';

import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import { useT } from '@/lib/use-language';

type SidebarClearDialogProps = {
  readonly onConfirm: MaybeAsyncAction;
  readonly onOpenChangeAction: (open: boolean) => void;
  readonly open: boolean;
};

export const SidebarClearDialog = ({
  onConfirm,
  onOpenChangeAction,
  open,
}: SidebarClearDialogProps) => {
  const t = useT();

  return (
    <ConfirmDialog
      confirmLabel={t('conversation.delete')}
      description={t('conversation.deleteAllDescription')}
      destructive
      errorMessage={t('conversation.deleteAllError')}
      onConfirm={onConfirm}
      onOpenChange={onOpenChangeAction}
      open={open}
      title={t('conversation.deleteAllTitle')}
    />
  );
};
