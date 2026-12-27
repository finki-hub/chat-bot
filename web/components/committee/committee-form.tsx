import type { ChangeEvent, KeyboardEvent } from 'react';

import { X } from 'lucide-react';

import type { CommitteeFormState as FormState } from '@/lib/committee-draft';
import type { Professor } from '@/lib/committee-types';

import { MentorPicker } from '@/components/committee/committee-mentor-picker';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Spinner } from '@/components/ui/spinner';
import { Textarea } from '@/components/ui/textarea';
import { STUDY_PROGRAMS } from '@/lib/committee-programs';
import { useT } from '@/lib/use-language';
import { cn } from '@/lib/utils';

type CommitteeFormProps = {
  form: FormState;
  keywordDraft: string;
  mentorError: boolean;
  onLoadProfessors: () => void;
  onSubmit: () => void;
  professors: Professor[];
  professorsError: boolean;
  professorsLoading: boolean;
  // Until then the server's form is on screen, and typed text would be lost.
  ready: boolean;
  setForm: (value: ((previous: FormState) => FormState) | FormState) => void;
  setKeywordDraft: (value: string) => void;
  setMentorError: (value: boolean) => void;
  setTitleError: (value: boolean) => void;
  submitting: boolean;
  titleError: boolean;
};

const keywordInputId = 'committee-keywords';
const LINE_BREAKS = /[\r\n]+/gu;

const OptionalLabel = ({
  children,
  htmlFor,
}: {
  children: string;
  htmlFor: string;
}) => {
  const t = useT();

  return (
    <div className="flex items-baseline justify-between gap-2">
      <label
        className="text-sm font-medium text-foreground"
        htmlFor={htmlFor}
      >
        {children}
      </label>
      <span className="text-xs text-muted-foreground">
        {t('committee.optional')}
      </span>
    </div>
  );
};

export const CommitteeForm = ({
  form,
  keywordDraft,
  mentorError,
  onLoadProfessors,
  onSubmit,
  professors,
  professorsError,
  professorsLoading,
  ready,
  setForm,
  setKeywordDraft,
  setMentorError,
  setTitleError,
  submitting,
  titleError,
}: CommitteeFormProps) => {
  const t = useT();

  const titleId = 'committee-title';
  const abstractId = 'committee-abstract';
  const researchAreaId = 'committee-research-area';
  const studyProgramId = 'committee-study-program';
  const mentorFieldsetId = 'committee-mentor-mode';
  const titleDescription = titleError ? `${titleId}-error` : undefined;

  // Keep a programme typed before this was a list, so an old draft loses nothing.
  const programOptions: readonly string[] =
    form.studyProgram === '' ||
    (STUDY_PROGRAMS as readonly string[]).includes(form.studyProgram)
      ? STUDY_PROGRAMS
      : [...STUDY_PROGRAMS, form.studyProgram];

  const addKeyword = () => {
    const normalized = keywordDraft
      .split(',')
      .map((part) => part.trim().toLowerCase())
      .filter((part) => part.length > 0);
    if (normalized.length === 0) return;

    setForm((previous) => {
      const keywords = [...previous.keywords];
      for (const keyword of normalized) {
        if (!keywords.includes(keyword)) keywords.push(keyword);
      }
      return { ...previous, keywords };
    });
    setKeywordDraft('');
  };

  const removeKeyword = (keyword: string) => {
    setForm((previous) => ({
      ...previous,
      keywords: previous.keywords.filter((item) => item !== keyword),
    }));
  };

  const handleKeywordKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'Enter' || event.key === ',') {
      event.preventDefault();
      addKeyword();
    } else if (keywordDraft === '' && event.key === 'Backspace') {
      setForm((previous) => ({
        ...previous,
        keywords: previous.keywords.slice(0, -1),
      }));
    }
  };

  return (
    <form
      className="space-y-5 rounded-2xl border border-border bg-card p-4 shadow-sm sm:p-6"
      data-testid="committee-form"
      inert={!ready}
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      <div className="space-y-1.5">
        <label
          className="block text-sm font-medium text-foreground"
          htmlFor={titleId}
        >
          {t('committee.titleField')}
        </label>
        <Textarea
          aria-describedby={titleDescription}
          aria-invalid={titleError}
          aria-required="true"
          className="min-h-9 resize-none"
          id={titleId}
          onChange={(event: ChangeEvent<HTMLTextAreaElement>) => {
            const title = event.target.value.replaceAll(LINE_BREAKS, ' ');
            setForm((previous) => ({ ...previous, title }));
            if (titleError) setTitleError(false);
          }}
          onKeyDown={(event: KeyboardEvent<HTMLTextAreaElement>) => {
            if (event.key !== 'Enter' || event.nativeEvent.isComposing) {
              return;
            }

            event.preventDefault();
            event.currentTarget.form?.requestSubmit();
          }}
          placeholder={t('committee.titlePlaceholder')}
          rows={1}
          value={form.title}
        />
        {titleError ? (
          <p
            className="text-xs text-destructive"
            id={`${titleId}-error`}
            role="alert"
          >
            {t('committee.error.titleRequired')}
          </p>
        ) : null}
      </div>

      <div className="space-y-1.5">
        <OptionalLabel htmlFor={abstractId}>
          {t('committee.abstract')}
        </OptionalLabel>
        <Textarea
          aria-describedby={`${abstractId}-help`}
          id={abstractId}
          onChange={(event: ChangeEvent<HTMLTextAreaElement>) => {
            setForm((previous) => ({
              ...previous,
              abstract: event.target.value,
            }));
          }}
          placeholder={t('committee.abstractPlaceholder')}
          rows={4}
          value={form.abstract}
        />
        <p
          className="text-xs text-muted-foreground"
          id={`${abstractId}-help`}
        >
          {t('committee.abstractHelp')}
        </p>
      </div>

      <div className="space-y-1.5">
        <OptionalLabel htmlFor={keywordInputId}>
          {t('committee.keywords')}
        </OptionalLabel>
        <div className="flex min-h-9 flex-wrap items-center gap-1.5 rounded-md border border-input bg-transparent px-3 py-1 shadow-xs transition-[color,box-shadow] focus-within:border-ring focus-within:ring-[3px] focus-within:ring-ring dark:bg-input/30">
          {form.keywords.map((keyword) => (
            <span
              className="inline-flex items-center gap-1 rounded-md bg-secondary px-2 py-0.5 text-xs font-medium text-secondary-foreground"
              key={keyword}
            >
              {keyword}
              <button
                aria-label={`${t('committee.removeKeyword')} ${keyword}`}
                className="inline-flex size-4 items-center justify-center rounded-sm hover:bg-secondary-foreground/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:size-7"
                onClick={() => {
                  removeKeyword(keyword);
                }}
                type="button"
              >
                <X className="size-3" />
              </button>
            </span>
          ))}
          <input
            aria-describedby={`${keywordInputId}-help`}
            aria-label={t('committee.keywords')}
            className="min-w-[8rem] flex-1 bg-transparent py-0.5 text-base outline-none placeholder:text-muted-foreground md:pointer-fine:text-sm"
            data-testid="committee-keywords-input"
            id={keywordInputId}
            onBlur={() => {
              addKeyword();
            }}
            onChange={(event: ChangeEvent<HTMLInputElement>) => {
              setKeywordDraft(event.target.value);
            }}
            onKeyDown={handleKeywordKeyDown}
            placeholder={
              form.keywords.length === 0
                ? t('committee.keywordsPlaceholder')
                : ''
            }
            value={keywordDraft}
          />
        </div>
        <p
          className="text-xs text-muted-foreground"
          id={`${keywordInputId}-help`}
        >
          {t('committee.keywordsHelp')}
        </p>
      </div>

      <div className="grid gap-5 sm:grid-cols-2">
        <div className="space-y-1.5">
          <OptionalLabel htmlFor={researchAreaId}>
            {t('committee.researchArea')}
          </OptionalLabel>
          <Input
            id={researchAreaId}
            onChange={(event: ChangeEvent<HTMLInputElement>) => {
              setForm((previous) => ({
                ...previous,
                researchArea: event.target.value,
              }));
            }}
            placeholder={t('committee.researchAreaPlaceholder')}
            value={form.researchArea}
          />
        </div>

        <div className="space-y-1.5">
          <OptionalLabel htmlFor={studyProgramId}>
            {t('committee.studyProgram')}
          </OptionalLabel>
          <select
            className={cn(
              'h-9 w-full min-w-0 rounded-md border border-input bg-transparent px-3 py-1 text-base shadow-xs outline-none transition-[color,box-shadow] focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring md:pointer-fine:text-sm dark:bg-input/30',
              form.studyProgram === '' && 'text-muted-foreground',
            )}
            id={studyProgramId}
            onChange={(event: ChangeEvent<HTMLSelectElement>) => {
              setForm((previous) => ({
                ...previous,
                studyProgram: event.target.value,
              }));
            }}
            value={form.studyProgram}
          >
            <option value="">{t('committee.studyProgramNone')}</option>
            {programOptions.map((program) => (
              <option
                className="text-foreground"
                key={program}
                value={program}
              >
                {program}
              </option>
            ))}
          </select>
        </div>
      </div>

      <fieldset className="space-y-3">
        <legend className="text-sm font-medium text-foreground">
          {t('committee.mentorMode.label')}
        </legend>
        <div className="flex flex-col gap-2 sm:flex-row">
          <label
            className={cn(
              'flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2.5 text-sm transition-colors',
              form.hasMentor
                ? 'border-border bg-card'
                : 'border-primary/40 bg-primary/5',
            )}
            htmlFor={`${mentorFieldsetId}-none`}
          >
            <input
              aria-label={t('committee.mentorMode.none')}
              checked={!form.hasMentor}
              className="size-4"
              id={`${mentorFieldsetId}-none`}
              name={mentorFieldsetId}
              onChange={() => {
                setForm((previous) => ({
                  ...previous,
                  hasMentor: false,
                  mentor: '',
                }));
                setMentorError(false);
              }}
              type="radio"
              value="none"
            />
            {t('committee.mentorMode.none')}
          </label>
          <label
            className={cn(
              'flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2.5 text-sm transition-colors',
              form.hasMentor
                ? 'border-primary/40 bg-primary/5'
                : 'border-border bg-card',
            )}
            htmlFor={`${mentorFieldsetId}-given`}
          >
            <input
              aria-label={t('committee.mentorMode.given')}
              checked={form.hasMentor}
              className="size-4"
              id={`${mentorFieldsetId}-given`}
              name={mentorFieldsetId}
              onChange={() => {
                setForm((previous) => ({ ...previous, hasMentor: true }));
              }}
              type="radio"
              value="given"
            />
            {t('committee.mentorMode.given')}
          </label>
        </div>
      </fieldset>

      {form.hasMentor ? (
        <div className="space-y-1.5">
          <label
            className="block text-sm font-medium text-foreground"
            htmlFor={mentorFieldsetId}
          >
            {t('committee.mentorPicker')}
          </label>
          <MentorPicker
            mentor={form.mentor}
            mentorError={mentorError}
            onLoadProfessors={onLoadProfessors}
            onSelect={(value) => {
              setForm((previous) => ({ ...previous, mentor: value }));
              if (mentorError) setMentorError(false);
            }}
            professors={professors}
            professorsError={professorsError}
            professorsLoading={professorsLoading}
            selectId={mentorFieldsetId}
          />
        </div>
      ) : null}

      <Button
        aria-busy={submitting}
        className="w-full pointer-coarse:min-h-11 sm:w-auto"
        data-testid="committee-submit"
        disabled={submitting}
        type="submit"
      >
        {submitting ? (
          <>
            <Spinner className="size-4" />
            {t('committee.submitting')}
          </>
        ) : (
          t('committee.submit')
        )}
      </Button>
      <p className="text-xs text-muted-foreground">
        {t('committee.draftNote')}
      </p>
    </form>
  );
};
