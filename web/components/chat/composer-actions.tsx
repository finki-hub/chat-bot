import {
  ArrowUp,
  Brain,
  KeyRound,
  Loader2,
  Sparkles,
  Square,
} from 'lucide-react';
import { type MouseEvent, useId } from 'react';

import { WebSearchChip } from '@/components/chat/web-search-chip';
import { Button } from '@/components/ui/button';
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from '@/components/ui/popover';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { formatClockTime } from '@/lib/clock-time';
import { composerToggleClass } from '@/lib/composer-toggle';
import { fill, formatQuotaLeft, isSingular, type Translate } from '@/lib/i18n';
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
import { useT } from '@/lib/use-language';
import { cn } from '@/lib/utils';

export type ComposerActionsProps = {
  availableProviders: ReadonlySet<string>;
  disabled?: boolean;
  groups: ModelGroup[];
  isBusy: boolean;
  model: string;
  modelPlaceholder: string;
  modelSelectDisabled: boolean;
  modelsLoading?: boolean;
  onButtonClick: (event: MouseEvent) => void;
  onModelChange: (model: string) => void;
  // Sends the typed question once the current answer is finished.
  onQueue: (() => void) | undefined;
  onReasoningChange: (reasoning: boolean) => void;
  reasoning: boolean;
  showModelPlaceholder: boolean;
  status: ComposerStatus;
  submitDisabled: boolean;
};

export type ComposerStatus = 'error' | 'ready' | 'streaming' | 'submitted';

const getOptionAccess = (
  t: Translate,
  entry: ModelGroup['models'][number],
  availableProviders: ReadonlySet<string>,
) => {
  const available = isModelAvailable(entry, availableProviders);
  const sponsored = isSponsoredModel(entry);
  let accessLabel = t('composer.apiKeyRequired');

  if (sponsored) {
    accessLabel = t('composer.free');
  } else if (entry.availability === 'unavailable') {
    accessLabel = t('composer.modelUnavailable');
  }

  return { accessLabel, available, sponsored };
};

type SponsoredQuota = NonNullable<
  ModelGroup['models'][number]['sponsored_quota']
>;

// "Уште 28 од 30 бесплатни прашања. Се обновуваат во 01:00."
const quotaSentence = (
  t: Translate,
  { limit, remaining, resets_at: resetsAt }: SponsoredQuota,
): string => {
  const left =
    remaining === 0
      ? t('composer.quotaNone')
      : formatQuotaLeft(t, remaining, limit);
  const renewal = formatClockTime(resetsAt);
  return renewal === null
    ? left
    : `${left} ${fill(t('composer.quotaRenewal'), { time: renewal })}`;
};

// Once the user's or everyone's questions run out, the free model is no longer
// sponsored, and its quota can still count some as left.
const freeQuota = (
  model: ModelGroup['models'][number] | undefined,
): SponsoredQuota | undefined =>
  model?.sponsored_quota === undefined || isSponsoredModel(model)
    ? model?.sponsored_quota
    : { ...model.sponsored_quota, remaining: 0 };

// The quota shows up front, not only in the menu, unless the user's own key
// answers instead.
const selectedQuota = (
  model: ModelGroup['models'][number] | undefined,
  hidden: boolean,
): SponsoredQuota | undefined =>
  hidden || model?.availability === 'byok' ? undefined : freeQuota(model);

// The trigger's aria-label replaces its content as the name, so the quota is
// exposed as its description instead.
const SelectedQuota = ({
  descriptionId,
  quota,
}: {
  descriptionId: string;
  quota: SponsoredQuota;
}) => {
  const t = useT();

  return (
    <>
      <span
        aria-hidden="true"
        className="shrink-0 tabular-nums text-muted-foreground/80"
        data-testid="composer-model-quota"
      >
        {fill(t('composer.quotaLeft'), { count: String(quota.remaining) })}
      </span>
      <span
        hidden
        id={descriptionId}
      >
        {quotaSentence(t, quota)}
      </span>
    </>
  );
};

const QuotaNote = ({
  id,
  quota,
}: {
  id: string;
  quota: SponsoredQuota | undefined;
}) => {
  const t = useT();

  return quota === undefined ? null : (
    <p
      className="sticky top-0 z-10 max-w-72 bg-popover px-2 py-1.5 text-xs text-pretty text-muted-foreground"
      data-testid="model-quota-note"
      id={id}
    >
      {quotaSentence(t, quota)}
    </p>
  );
};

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

// The own-key models are listed only for people who saved a key for them, so
// most students have a single model and see just how many questions are left.
const usableGroups = (
  groups: readonly ModelGroup[],
  availableProviders: ReadonlySet<string>,
  selected: string,
): ModelGroup[] =>
  groups
    .map(({ models, provider }) => ({
      models: models.filter(
        (entry) =>
          entry.id === selected ||
          // Stays with its renewal time once the free questions run out.
          entry.sponsored_quota !== undefined ||
          isModelAvailable(entry, availableProviders),
      ),
      provider,
    }))
    .filter(({ models }) => models.length > 0);

const SINGLE_MODEL_CLASS =
  'max-w-40 shrink-0 truncate px-1.5 text-xs font-medium tabular-nums text-muted-foreground sm:px-3';

const SingleModel = ({
  loading,
  name,
  quota,
}: {
  loading: boolean;
  name: string | undefined;
  quota: SponsoredQuota | undefined;
}) => {
  const t = useT();
  if (loading) {
    return (
      <output className="px-3 text-muted-foreground">
        <span className="sr-only">{t('composer.modelsLoading')}</span>
        <Loader2
          aria-hidden="true"
          className="size-3.5 animate-spin"
        />
      </output>
    );
  }

  if (quota === undefined) {
    return name === undefined ? null : (
      <span
        className={SINGLE_MODEL_CLASS}
        data-testid="composer-single-model"
      >
        {name}
      </span>
    );
  }

  const count = { count: String(quota.remaining) };
  const questions = isSingular(t, quota.remaining)
    ? t('composer.quotaQuestionsOne')
    : t('composer.quotaQuestions');

  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          className={cn(
            SINGLE_MODEL_CLASS,
            'min-h-11 rounded-full transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:pointer-fine:min-h-8',
          )}
          data-testid="composer-single-model"
          title={quotaSentence(t, quota)}
          type="button"
        >
          <span aria-hidden="true">
            <span className="max-[389px]:hidden">{fill(questions, count)}</span>
            <span className="min-[390px]:hidden">
              {fill(t('composer.quotaLeft'), count)}
            </span>
          </span>
          <span className="sr-only">{quotaSentence(t, quota)}</span>
        </button>
      </PopoverTrigger>
      <PopoverContent
        className="w-auto max-w-64 px-3 py-2 text-xs"
        collisionPadding={16}
        data-testid="quota-popover"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
        }}
        // Just a sentence: as a dialog it would keep typing out of the message field.
        role="note"
        side="top"
      >
        {quotaSentence(t, quota)}
      </PopoverContent>
    </Popover>
  );
};

const ModelMenu = ({
  availableProviders,
  disabled,
  groups,
  model,
  onModelChange,
  placeholder,
  quota,
}: {
  availableProviders: ReadonlySet<string>;
  disabled: boolean;
  groups: readonly ModelGroup[];
  model: string;
  onModelChange: (model: string) => void;
  // Shown instead of the model's name while the list is not usable.
  placeholder: string | undefined;
  quota: SponsoredQuota | undefined;
}) => {
  const t = useT();
  const id = useId();
  const noteId = useId();
  const models = groups.flatMap((group) => group.models);
  const menuQuota = freeQuota(
    models.find((entry) => entry.sponsored_quota !== undefined),
  );
  const label =
    placeholder ??
    models.find((entry) => entry.id === model)?.name ??
    t('composer.model');

  return (
    <Select
      disabled={disabled}
      onValueChange={onModelChange}
      value={model}
    >
      <SelectTrigger
        aria-describedby={quota === undefined ? undefined : id}
        aria-label={t('composer.model')}
        className="min-h-11 min-w-0 w-fit max-w-[max(8rem,calc(100vw-12rem))] shrink-0 gap-1.5 overflow-hidden rounded-full border-0 bg-transparent px-3 text-xs font-medium text-muted-foreground shadow-none *:data-[slot=select-value]:min-w-0 hover:bg-muted hover:text-foreground sm:max-w-[240px] sm:pointer-fine:min-h-8"
        data-testid="composer-model"
        size="sm"
      >
        <Sparkles
          aria-hidden="true"
          className="size-3.5 max-sm:hidden"
        />
        <SelectValue placeholder={label}>{label}</SelectValue>
        {quota === undefined ? null : (
          <SelectedQuota
            descriptionId={id}
            quota={quota}
          />
        )}
      </SelectTrigger>
      <SelectContent
        align="end"
        collisionPadding={{ bottom: 12, left: 12, right: 12, top: 56 }}
        position="popper"
      >
        <QuotaNote
          id={noteId}
          quota={menuQuota}
        />
        {groups.map((group) => (
          <SelectGroup key={group.provider}>
            <SelectLabel data-testid="model-provider-label">
              {providerLabel(t, group.provider)}
            </SelectLabel>
            {group.models.map((entry) => {
              const { accessLabel, available, sponsored } = getOptionAccess(
                t,
                entry,
                availableProviders,
              );
              const optionLabel =
                available && !sponsored
                  ? entry.name
                  : `${entry.name} ${accessLabel}`;
              const unavailable =
                !available && entry.availability === 'unavailable';

              return (
                <SelectItem
                  aria-describedby={
                    entry.sponsored_quota === undefined ? undefined : noteId
                  }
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
                        {unavailable ? null : <KeyRound aria-hidden="true" />}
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
  onQueue,
  onReasoningChange,
  reasoning,
  showModelPlaceholder,
  status,
  submitDisabled,
}: ComposerActionsProps) => {
  const t = useT();

  const selectedModel = groups
    .flatMap((group) => group.models)
    .find((entry) => entry.id === model);
  const quota = selectedQuota(selectedModel, showModelPlaceholder);
  const shownGroups = usableGroups(groups, availableProviders, model);
  const [onlyModel, ...otherModels] = shownGroups.flatMap(
    (group) => group.models,
  );
  // The menu also says why a lone model cannot be used.
  const menuShown =
    modelsLoading !== true &&
    (showModelPlaceholder ||
      onlyModel === undefined ||
      otherModels.length > 0 ||
      (quota === undefined &&
        !isModelAvailable(onlyModel, availableProviders)));
  const mandatoryReasoning = isReasoningMandatoryModel(model);
  const reasoningEnabled = isReasoningEnabledForModel(model, reasoning);
  return (
    <>
      {quota?.remaining === 0 ? (
        <p
          className="px-4 pb-1 text-xs sideways:pt-2 text-muted-foreground"
          data-composer-note
          data-testid="quota-used-up"
        >
          {quotaSentence(t, quota)}
        </p>
      ) : null}
      <div className="flex items-center gap-1.5 px-2 pb-2 sideways:ml-auto sideways:py-1">
        <div
          className="flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto overscroll-x-contain pb-0.5 sm:justify-end"
          data-testid="composer-chip-scroll"
        >
          <Button
            aria-label={t('composer.reasoning')}
            aria-pressed={reasoningEnabled}
            className={composerToggleClass(reasoningEnabled, !menuShown)}
            data-testid="composer-reasoning"
            disabled={
              disabled || mandatoryReasoning || !isReasoningCapableModel(model)
            }
            onClick={() => {
              onReasoningChange(!reasoningEnabled);
            }}
            size="sm"
            type="button"
            variant="ghost"
          >
            <Brain
              aria-hidden="true"
              className="size-3.5"
            />
            <span className={menuShown ? 'hidden roomy:inline' : undefined}>
              {t('composer.reasoning')}
            </span>
          </Button>
          <WebSearchChip
            disabled={disabled}
            labelled={!menuShown}
          />
          {menuShown ? (
            <ModelMenu
              availableProviders={availableProviders}
              disabled={modelSelectDisabled}
              groups={shownGroups}
              model={model}
              onModelChange={onModelChange}
              placeholder={showModelPlaceholder ? modelPlaceholder : undefined}
              quota={quota}
            />
          ) : (
            <SingleModel
              loading={modelsLoading === true}
              name={selectedModel?.name}
              quota={quota}
            />
          )}
        </div>
        {onQueue === undefined ? null : (
          <Button
            aria-label={t('composer.queue')}
            className="size-11 shrink-0 rounded-full transition-transform active:scale-95 sm:pointer-fine:size-9"
            data-testid="composer-queue"
            onClick={onQueue}
            size="icon"
            title={t('composer.queue')}
            type="button"
            variant="secondary"
          >
            <ArrowUp
              aria-hidden="true"
              className="size-4"
            />
          </Button>
        )}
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
    </>
  );
};
