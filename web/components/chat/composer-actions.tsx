import {
  ArrowUp,
  Brain,
  KeyRound,
  Loader2,
  Sparkles,
  Square,
} from 'lucide-react';
import { useId } from 'react';

import { WebSearchChip } from '@/components/chat/web-search-chip';
import { Button } from '@/components/ui/button';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { t } from '@/lib/i18n';
import {
  isModelAvailable,
  isSponsoredModel,
  type ModelGroup,
  providerLabel,
} from '@/lib/model-catalog';
import {
  isReasoningCapableModel,
  isReasoningEnabledForModel,
  isReasoningMandatoryModel,
} from '@/lib/reasoning';

export type ComposerActionsProps = {
  availableProviders: ReadonlySet<string>;
  disabled?: boolean;
  groups: ModelGroup[];
  isBusy: boolean;
  model: string;
  modelPlaceholder: string;
  modelSelectDisabled: boolean;
  modelsLoading?: boolean;
  onButtonClick: () => void;
  onModelChange: (model: string) => void;
  onReasoningChange: (reasoning: boolean) => void;
  reasoning: boolean;
  showModelPlaceholder: boolean;
  status: ComposerStatus;
  submitDisabled: boolean;
};

export type ComposerStatus = 'error' | 'ready' | 'streaming' | 'submitted';

const getOptionAccess = (
  entry: ModelGroup['models'][number],
  availableProviders: ReadonlySet<string>,
) => {
  const available = isModelAvailable(entry, availableProviders);
  const sponsored = isSponsoredModel(entry);
  const quota = entry.sponsored_quota;
  const quotaLabel =
    quota === undefined ? null : `${quota.remaining}/${quota.limit}`;
  const quotaSuffix =
    quotaLabel === null
      ? ''
      : `, ${t('composer.quotaRemaining')} ${quotaLabel}`;
  let accessLabel = t('composer.apiKeyRequired');

  if (sponsored) {
    accessLabel = `${t('composer.free')}${quotaSuffix}`;
  } else if (entry.availability === 'unavailable') {
    accessLabel = t('composer.modelUnavailable');
  }

  return { accessLabel, available, quotaLabel, sponsored };
};

// Free models show their remaining quota up front, not only in the menu.
const useSelectedQuota = (
  model: ModelGroup['models'][number] | undefined,
  availableProviders: ReadonlySet<string>,
  hidden: boolean,
) => {
  const id = useId();
  const label =
    hidden || model === undefined || !isSponsoredModel(model)
      ? null
      : getOptionAccess(model, availableProviders).quotaLabel;
  return { describedBy: label === null ? undefined : id, id, label };
};

// The trigger's aria-label replaces its content as the name, so the quota is
// exposed as its description instead.
const SelectedQuota = ({
  descriptionId,
  quota,
}: {
  descriptionId: string;
  quota: string;
}) => (
  <>
    <span
      aria-hidden="true"
      className="shrink-0 tabular-nums text-muted-foreground/80"
      data-testid="composer-model-quota"
    >
      {quota}
    </span>
    <span
      hidden
      id={descriptionId}
    >
      {`${t('composer.quotaRemaining')}: ${quota}`}
    </span>
  </>
);

const SubmitIcon = ({
  isBusy,
  status,
}: {
  isBusy: boolean;
  status: ComposerStatus;
}) => {
  if (status === 'submitted') {
    return (
      <Loader2
        aria-hidden="true"
        className="size-4 animate-spin"
      />
    );
  }
  if (isBusy) {
    return (
      <Square
        aria-hidden="true"
        className="size-4 fill-current"
      />
    );
  }
  return (
    <ArrowUp
      aria-hidden="true"
      className="size-4"
    />
  );
};

export const ComposerActions = ({
  availableProviders,
  disabled = false,
  groups,
  isBusy,
  model,
  modelPlaceholder,
  modelSelectDisabled,
  modelsLoading,
  onButtonClick,
  onModelChange,
  onReasoningChange,
  reasoning,
  showModelPlaceholder,
  status,
  submitDisabled,
}: ComposerActionsProps) => {
  const selectedModel = groups
    .flatMap((group) => group.models)
    .find((entry) => entry.id === model);
  const quota = useSelectedQuota(
    selectedModel,
    availableProviders,
    showModelPlaceholder,
  );
  const mandatoryReasoning = isReasoningMandatoryModel(model);
  const reasoningEnabled = isReasoningEnabledForModel(model, reasoning);
  const triggerLabel = showModelPlaceholder
    ? modelPlaceholder
    : (selectedModel?.name ?? modelPlaceholder);

  return (
    <div className="flex items-center gap-1.5 px-2 pb-2">
      <div
        className="flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto overscroll-x-contain pb-0.5 sm:justify-end"
        data-testid="composer-chip-scroll"
      >
        <Button
          aria-label={t('composer.reasoning')}
          aria-pressed={reasoningEnabled}
          className="min-h-11 min-w-11 w-fit shrink-0 gap-1.5 rounded-full px-0 text-xs font-medium sm:px-3 sm:pointer-fine:min-h-8"
          data-testid="composer-reasoning"
          disabled={
            disabled || mandatoryReasoning || !isReasoningCapableModel(model)
          }
          onClick={() => {
            onReasoningChange(!reasoningEnabled);
          }}
          size="sm"
          type="button"
          variant={reasoningEnabled ? 'default' : 'ghost'}
        >
          <Brain
            aria-hidden="true"
            className="size-3.5"
          />
          <span className="hidden sm:inline">{t('composer.reasoning')}</span>
        </Button>
        <WebSearchChip disabled={disabled} />
        <Select
          disabled={modelSelectDisabled}
          onValueChange={onModelChange}
          value={model}
        >
          <SelectTrigger
            aria-describedby={quota.describedBy}
            aria-label={t('composer.model')}
            className="min-h-11 min-w-0 w-fit max-w-[calc(100vw-14.5rem)] shrink-0 gap-1.5 overflow-hidden rounded-full border-0 bg-transparent px-3 text-xs font-medium text-muted-foreground shadow-none *:data-[slot=select-value]:min-w-0 hover:bg-muted hover:text-foreground sm:max-w-[240px] sm:pointer-fine:min-h-8"
            data-testid="composer-model"
            size="sm"
          >
            {modelsLoading === true ? (
              <Loader2
                aria-hidden="true"
                className="size-3.5 animate-spin"
              />
            ) : (
              <Sparkles
                aria-hidden="true"
                className="size-3.5"
              />
            )}
            <SelectValue placeholder={modelPlaceholder}>
              {triggerLabel}
            </SelectValue>
            {quota.label === null ? null : (
              <SelectedQuota
                descriptionId={quota.id}
                quota={quota.label}
              />
            )}
          </SelectTrigger>
          <SelectContent
            align="end"
            collisionPadding={{ bottom: 12, left: 12, right: 12, top: 56 }}
            position="popper"
          >
            {groups.map((group) => (
              <SelectGroup key={group.provider}>
                <SelectLabel data-testid="model-provider-label">
                  {providerLabel(group.provider)}
                </SelectLabel>
                {group.models.map((entry) => {
                  const { accessLabel, available, quotaLabel, sponsored } =
                    getOptionAccess(entry, availableProviders);
                  const optionLabel =
                    available && !sponsored
                      ? entry.name
                      : `${entry.name} ${accessLabel}`;
                  const unavailable =
                    !available && entry.availability === 'unavailable';

                  return (
                    <SelectItem
                      aria-label={optionLabel}
                      className="data-[disabled]:opacity-75"
                      disabled={!available}
                      key={entry.id}
                      textValue={optionLabel}
                      value={entry.id}
                    >
                      <span className="flex min-w-0 flex-1 items-center justify-between gap-3">
                        <span className="truncate">{entry.name}</span>
                        {sponsored ? (
                          <span
                            aria-label={accessLabel}
                            className="flex shrink-0 items-center gap-1 rounded-full bg-muted px-1.5 py-0.5 text-xs text-muted-foreground"
                            data-testid={`model-free-badge-${entry.id}`}
                          >
                            <span>{t('composer.free')}</span>
                            {quotaLabel === null ? null : (
                              <span
                                aria-label={`${t('composer.quotaRemaining')}: ${quotaLabel}`}
                              >
                                {quotaLabel}
                              </span>
                            )}
                          </span>
                        ) : null}
                        {entry.provider === 'ollama' &&
                        typeof entry.loaded === 'boolean' ? (
                          <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
                            {entry.loaded
                              ? t('composer.modelLoaded')
                              : t('composer.modelNotLoaded')}
                          </span>
                        ) : null}
                        {available ? null : (
                          <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
                            {unavailable ? null : (
                              <KeyRound aria-hidden="true" />
                            )}
                            {accessLabel}
                          </span>
                        )}
                      </span>
                    </SelectItem>
                  );
                })}
              </SelectGroup>
            ))}
          </SelectContent>
        </Select>
      </div>
      <Button
        aria-label={isBusy ? t('composer.stop') : t('composer.send')}
        className="size-11 shrink-0 rounded-full transition-transform active:scale-95 sm:pointer-fine:size-9"
        data-testid="composer-submit"
        disabled={submitDisabled}
        onClick={onButtonClick}
        size="icon"
        type="button"
      >
        <SubmitIcon
          isBusy={isBusy}
          status={status}
        />
      </Button>
    </div>
  );
};
