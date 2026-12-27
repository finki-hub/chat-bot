import type { CommitteeAlternative, Professor } from '@/lib/committee-types';

import {
  ProfessorAvatar,
  ProfessorLinks,
} from '@/components/committee/committee-person-card';
import { Button } from '@/components/ui/button';
import { formatDefenseCount } from '@/lib/committee-format';
import { findProfessor } from '@/lib/committee-professors';
import { useT } from '@/lib/use-language';

const sameMembers = (a: string[], b: string[]): boolean =>
  a.length === b.length && a.every((name) => b.includes(name));

const AlternativeRow = ({
  alternative,
  chooseLabel,
  onChoose,
  professors,
  selectedMentor,
  showMembers,
}: {
  alternative: CommitteeAlternative;
  chooseLabel: string;
  onChoose: (alternative: CommitteeAlternative) => void;
  professors: Professor[];
  selectedMentor: string;
  showMembers: boolean;
}) => {
  const t = useT();

  const showMentor =
    alternative.mentor !== null && alternative.mentor !== selectedMentor;
  const mentorProfessor = alternative.mentor
    ? findProfessor(alternative.mentor, professors)
    : undefined;
  const defenses = alternative.supporting_diploma_ids.length;
  const isPaperBased = alternative.mentor_basis === 'papers';

  return (
    <li className="flex flex-col rounded-lg border border-border bg-card p-3">
      {showMentor && alternative.mentor !== null ? (
        <div className="flex items-start gap-3">
          <ProfessorAvatar
            name={alternative.mentor}
            photo={mentorProfessor?.photo ?? null}
          />
          <div className="min-w-0 flex-1">
            <p className="text-sm font-semibold text-pretty wrap-anywhere text-foreground">
              {alternative.mentor}
            </p>
            {mentorProfessor &&
            (mentorProfessor.title || mentorProfessor.position) ? (
              <p className="text-sm text-muted-foreground">
                {[mentorProfessor.title, mentorProfessor.position]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
            ) : null}
            <div className="mt-1">
              <ProfessorLinks professor={mentorProfessor} />
            </div>
          </div>
        </div>
      ) : null}
      {showMembers && alternative.members.length > 0 ? (
        <p className="mt-2 text-sm text-muted-foreground">
          {t('committee.result.membersLabel')}: {alternative.members.join(', ')}
        </p>
      ) : null}
      {isPaperBased ? (
        <p className="mt-2 text-xs text-muted-foreground">
          {t('committee.result.paperBasis')}
        </p>
      ) : null}
      {!isPaperBased && defenses > 0 ? (
        <p className="mt-2 text-xs text-muted-foreground">
          {formatDefenseCount(t, defenses)}
        </p>
      ) : null}
      <Button
        aria-label={`${chooseLabel}: ${
          showMentor && alternative.mentor !== null
            ? alternative.mentor
            : alternative.members.join(', ')
        }`}
        className="mt-3 self-start pointer-coarse:min-h-11"
        onClick={() => {
          onChoose(alternative);
        }}
        size="sm"
        type="button"
        variant="outline"
      >
        {chooseLabel}
      </Button>
    </li>
  );
};

export const AlternativesSection = ({
  alternatives,
  mentorIsGiven,
  onChoose,
  professors,
  selectedMentor,
}: {
  alternatives: CommitteeAlternative[];
  mentorIsGiven: boolean;
  onChoose: (alternative: CommitteeAlternative) => void;
  professors: Professor[];
  selectedMentor: string;
}) => {
  const t = useT();

  if (alternatives.length === 0) return null;

  // With no mentor given, members follow the topic, so every mentor usually
  // gets the same pair; then the pair is shown once instead of on each card.
  const [first] = alternatives;
  const sharedMembers =
    !mentorIsGiven &&
    first !== undefined &&
    first.members.length > 0 &&
    alternatives.every((alternative) =>
      sameMembers(alternative.members, first.members),
    )
      ? first.members
      : null;

  return (
    <section className="space-y-3">
      <div>
        <h3 className="text-sm font-semibold text-foreground">
          {mentorIsGiven
            ? t('committee.result.alternatives')
            : t('committee.result.shortlist')}
        </h3>
        <p className="text-sm text-muted-foreground">
          {mentorIsGiven
            ? t('committee.result.alternativeConsider')
            : t('committee.result.shortlistHint')}
        </p>
        {sharedMembers ? (
          <p className="mt-1 text-sm text-foreground">
            {t('committee.result.sharedMembers')}: {sharedMembers.join(', ')}
          </p>
        ) : null}
      </div>
      <ul className="grid gap-3 sm:grid-cols-2">
        {alternatives.map((alternative) => (
          <AlternativeRow
            alternative={alternative}
            chooseLabel={
              mentorIsGiven
                ? t('committee.action.useMembers')
                : t('committee.action.chooseMentor')
            }
            key={`${alternative.mentor ?? 'none'}-${alternative.members.join('-')}`}
            onChoose={onChoose}
            professors={professors}
            selectedMentor={selectedMentor}
            showMembers={sharedMembers === null}
          />
        ))}
      </ul>
    </section>
  );
};
