/* eslint-disable camelcase -- API response fixtures use snake_case property names */
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { CommitteeFormState } from '@/lib/committee-draft';
import type { CommitteeAlternative, Professor } from '@/lib/committee-types';

import { AlternativesSection } from '@/components/committee/committee-alternatives';
import { CommitteeForm } from '@/components/committee/committee-form';
import { translators } from '@/lib/i18n';

const t = translators.mk;

const MEMBERS = ['Ристе Стојанов', 'Игор Мишковски'];
const MENTOR_SONJA = 'Соња Гиевска';
const MENTOR_MARJAN = 'Марјан Гушев';
const SHARED_LABEL = t('committee.result.sharedMembers');

const PROFESSORS: Professor[] = [
  {
    cabinet: 'Ф12',
    consultations: 'https://consultations.finki.ukim.mk/display/sonja',
    id: 1,
    mentor_eligible: true,
    name: MENTOR_SONJA,
    photo: null,
    position: 'Редовен професор',
    profile: 'https://finki.ukim.mk/sonja',
    title: 'д-р',
  },
];

const alternative = (
  mentor: string,
  members: string[] = MEMBERS,
): CommitteeAlternative => ({
  members,
  mentor,
  score: 1,
  supporting_diploma_ids: [],
});

const renderAlternatives = (alternatives: CommitteeAlternative[]) =>
  render(
    <AlternativesSection
      alternatives={alternatives}
      mentorIsGiven={false}
      onChoose={vi.fn<() => void>()}
      professors={PROFESSORS}
      selectedMentor="Игор Мишковски"
    />,
  );

const EMPTY_FORM: CommitteeFormState = {
  abstract: '',
  hasMentor: false,
  keywords: [],
  mentor: '',
  researchArea: '',
  studyProgram: '',
  title: '',
};

const renderForm = (
  form: Partial<CommitteeFormState> = {},
  onSubmit = vi.fn<() => void>(),
) =>
  render(
    <CommitteeForm
      form={{ ...EMPTY_FORM, ...form }}
      keywordDraft=""
      mentorError={false}
      onLoadProfessors={vi.fn<() => void>()}
      onSubmit={onSubmit}
      professors={PROFESSORS}
      professorsError={false}
      professorsLoading={false}
      ready
      setForm={vi.fn<() => void>()}
      setKeywordDraft={vi.fn<() => void>()}
      setMentorError={vi.fn<() => void>()}
      setTitleError={vi.fn<() => void>()}
      submitting={false}
      titleError={false}
    />,
  );

afterEach(() => {
  cleanup();
});

describe('other suggested mentors', () => {
  it('shows a committee shared by every mentor once', () => {
    renderAlternatives([alternative(MENTOR_SONJA), alternative(MENTOR_MARJAN)]);

    expect(
      screen.getByText(`${SHARED_LABEL}: ${MEMBERS.join(', ')}`),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(MEMBERS.join(', '), {
        exact: false,
        selector: 'li *',
      }),
    ).not.toBeInTheDocument();
  });

  it('shows each committee when they differ', () => {
    renderAlternatives([
      alternative(MENTOR_SONJA),
      alternative(MENTOR_MARJAN, ['Ристе Стојанов', MENTOR_SONJA]),
    ]);

    expect(
      screen.queryByText(SHARED_LABEL, { exact: false }),
    ).not.toBeInTheDocument();
    expect(
      screen.getAllByText(t('committee.result.membersLabel'), { exact: false }),
    ).toHaveLength(2);
  });

  it('gives a mentor the same title and links as the main cards', () => {
    renderAlternatives([alternative(MENTOR_SONJA)]);

    expect(screen.getByText('д-р · Редовен професор')).toBeInTheDocument();
    expect(
      screen.getByRole('link', { name: t('committee.profile') }),
    ).toHaveAttribute('href', 'https://finki.ukim.mk/sonja');
  });
});

describe('committee form fields', () => {
  it('offers the study programmes as a list', () => {
    renderForm();

    const select = screen.getByLabelText(t('committee.studyProgram'));

    expect(select.tagName).toBe('SELECT');
    expect(
      screen.getByRole('option', { name: 'Компјутерски науки' }),
    ).toBeInTheDocument();
  });

  it('keeps a programme typed before the list existed', () => {
    renderForm({ studyProgram: 'КИ' });

    expect(screen.getByLabelText(t('committee.studyProgram'))).toHaveValue(
      'КИ',
    );
  });

  it('submits when Enter is pressed in the title', async () => {
    const onSubmit = vi.fn<() => void>();
    const user = userEvent.setup();
    renderForm({ title: 'Тема' }, onSubmit);

    await user.click(screen.getByLabelText(t('committee.titleField')));
    await user.keyboard('{Enter}');

    expect(onSubmit).toHaveBeenCalledOnce();
  });
});
