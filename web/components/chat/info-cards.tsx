'use client';

import {
  CalendarPlus,
  CalendarRange,
  Clock,
  DoorOpen,
  ExternalLink,
  type LucideIcon,
  Mail,
  Map as MapIcon,
  MapPin,
  Navigation,
  UsersRound,
} from 'lucide-react';
import Image from 'next/image';
import { type ReactNode, useState } from 'react';

import type { ConsultationSlot, Person, Room, Semester } from '@/lib/widgets';

import { useInAnswer } from '@/components/chat/answer-context';
import { Button } from '@/components/ui/button';
import {
  type Building,
  embedMapUrl,
  googleMapsUrl,
  mapPictureUrl,
} from '@/lib/buildings';
import {
  consultationsCalendar,
  dayNumber,
  downloadCalendar,
  semesterCalendar,
  semesterLabel,
  type SemesterProgress,
  semesterProgress,
  shortDate,
} from '@/lib/calendar';
import { cardGrid } from '@/lib/card-grid';
import { readAt } from '@/lib/consultation-fields';
import { daysText, relativeDay } from '@/lib/day-text';
import { fill, type Translate } from '@/lib/i18n';
import { formatDocumentDate } from '@/lib/source-groups';
import { useT } from '@/lib/use-language';
import { cn } from '@/lib/utils';

const WHITESPACE = /\s+/u;
const SHOWN_SLOTS = 4;

const CARD = 'rounded-lg border border-border/70 bg-muted/20';
// A line of this small text is only 16px tall, so touch screens get a taller box.
const LINK =
  'inline-flex items-center gap-1 rounded-sm text-xs font-medium text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:min-h-7';

// A card with its title and action in a header above the content.
export const TitledCard = ({
  action,
  children,
  icon: Icon,
  label,
  subtitle,
  testId,
}: {
  action?: ReactNode;
  children: ReactNode;
  icon: LucideIcon;
  label: string;
  subtitle?: ReactNode;
  testId: string;
}) => (
  <section
    aria-label={label}
    className={CARD}
    data-testid={testId}
  >
    <header className="flex flex-wrap items-center justify-between gap-2 border-b border-border/60 px-3 py-2.5">
      <div className="flex min-w-0 items-center gap-2">
        <Icon
          aria-hidden="true"
          className="size-4 shrink-0 text-muted-foreground"
        />
        <div className="min-w-0">
          <h3 className="text-sm font-medium tracking-normal">{label}</h3>
          {subtitle}
        </div>
      </div>
      {action}
    </header>
    {children}
  </section>
);

export const ExternalLinkText = ({
  href,
  label,
}: {
  href: string;
  label: string;
}) =>
  useInAnswer()(href) ? null : (
    <a
      className={LINK}
      href={href}
      rel="noopener noreferrer"
      target="_blank"
    >
      {label}
      <ExternalLink
        aria-hidden="true"
        className="size-3"
      />
    </a>
  );

// The card's links that are present, in one wrapping row.
const CardLinks = ({
  className,
  links,
}: {
  className: string;
  links: ReadonlyArray<{ href: string | undefined; label: string }>;
}) => {
  const inAnswer = useInAnswer();
  const present = links.filter(
    (link): link is { href: string; label: string } =>
      link.href !== undefined && !inAnswer(link.href),
  );

  return present.length === 0 ? null : (
    <div className={`${className} flex flex-wrap gap-x-3 gap-y-1`}>
      {present.map((link) => (
        <ExternalLinkText
          href={link.href}
          key={link.label}
          label={link.label}
        />
      ))}
    </div>
  );
};

export const CalendarButton = ({
  onClick,
  title,
}: {
  onClick: () => void;
  title: string;
}) => {
  const t = useT();

  return (
    <Button
      className="min-h-11 sm:pointer-fine:min-h-8"
      onClick={onClick}
      size="sm"
      title={title}
      type="button"
      variant="outline"
    >
      <CalendarPlus aria-hidden="true" />
      {t('widgets.addToCalendar')}
    </Button>
  );
};

const initials = (name: string): string =>
  name
    .split(WHITESPACE)
    .slice(0, 2)
    .map((part) => part.charAt(0))
    .join('')
    .toLocaleUpperCase('mk');

const SlotRow = ({
  added,
  slot,
  today,
}: {
  // Shown by „Прикажи ги сите“, so it fades in.
  added: boolean;
  slot: ConsultationSlot;
  today: string;
}) => {
  const t = useT();

  const relative = relativeDay(t, dayNumber(slot.date) - dayNumber(today));

  return (
    <li
      className={cn(
        'flex flex-wrap items-baseline gap-x-3 gap-y-0.5 py-1.5 first:pt-0 last:pb-0',
        added &&
          'motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-300',
      )}
    >
      <span className="w-36 shrink-0 whitespace-nowrap text-sm font-medium">
        <time dateTime={slot.date}>{shortDate(t, slot.date)}</time>
        {relative === undefined ? null : (
          <span className="ml-1.5 rounded-full bg-primary/10 px-1.5 py-px text-[0.6875rem] font-medium text-primary">
            {relative}
          </span>
        )}
      </span>
      <span className="text-xs tabular-nums text-muted-foreground">
        {slot.starts}–{slot.ends}
      </span>
      {slot.place === undefined ? null : (
        <span className="inline-flex min-w-0 items-center gap-1 text-xs text-muted-foreground">
          <MapPin
            aria-hidden="true"
            className="size-3 shrink-0"
          />
          <span className="min-w-0 break-words">{slot.place}</span>
        </span>
      )}
      {slot.link === undefined ? null : (
        <span className="text-xs">
          <ExternalLinkText
            href={slot.link}
            label={t('widgets.joinOnline')}
          />
        </span>
      )}
    </li>
  );
};

// The slots are already limited to today and later by selectPeople.
const Consultations = ({
  person,
  today,
}: {
  person: Person;
  today: string;
}) => {
  const t = useT();

  const [expanded, setExpanded] = useState(false);
  const upcoming = person.consultations?.slots ?? [];
  const inAnswer = useInAnswer();
  const consultationsUrl = person.staff?.consultations;

  // Without times, a page the answer already links would leave a bare heading.
  if (
    upcoming.length === 0 &&
    (consultationsUrl === undefined || inAnswer(consultationsUrl))
  ) {
    return null;
  }

  const shown = expanded ? upcoming : upcoming.slice(0, SHOWN_SLOTS);

  return (
    <div className="border-t border-border/60 px-3 py-2.5">
      <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
        <h4 className="flex items-center gap-1.5 text-[0.6875rem] font-semibold uppercase tracking-wide text-muted-foreground">
          <Clock
            aria-hidden="true"
            className="size-3"
          />
          {t('widgets.consultations')}
        </h4>
        {person.consultations === undefined ? null : (
          <CalendarButton
            onClick={() => {
              if (person.consultations !== undefined) {
                downloadCalendar(
                  consultationsCalendar(t, person.consultations),
                  'konsultacii-finki.ics',
                );
              }
            }}
            title={t('widgets.consultationsCalendarHint')}
          />
        )}
      </div>
      {person.consultations?.updatedAt === undefined ? null : (
        <p className="mb-1.5 text-xs text-muted-foreground">
          {t('widgets.consultationsStale')}{' '}
          <time dateTime={person.consultations.updatedAt}>
            {readAt(person.consultations.updatedAt)}
          </time>
          .
        </p>
      )}
      {shown.length > 0 ? (
        <ul className="divide-y divide-border/50">
          {shown.map((slot, index) => (
            <SlotRow
              added={index >= SHOWN_SLOTS}
              key={`${slot.date}-${slot.starts}-${slot.place ?? ''}`}
              slot={slot}
              today={today}
            />
          ))}
        </ul>
      ) : null}
      <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1">
        {upcoming.length > SHOWN_SLOTS ? (
          <button
            className={LINK}
            onClick={() => {
              setExpanded(!expanded);
            }}
            type="button"
          >
            {expanded
              ? t('widgets.showLess')
              : `${t('widgets.showAll')} (${String(upcoming.length)})`}
          </button>
        ) : null}
        {consultationsUrl === undefined ? null : (
          <ExternalLinkText
            href={consultationsUrl}
            label={t('widgets.allConsultations')}
          />
        )}
      </div>
    </div>
  );
};

const Avatar = ({ name, photo }: { name: string; photo?: string }) => {
  const [failed, setFailed] = useState(false);

  return photo === undefined || failed ? (
    <span
      aria-hidden="true"
      className="flex size-12 shrink-0 items-center justify-center rounded-full bg-primary/10 text-sm font-semibold text-primary"
    >
      {initials(name)}
    </span>
  ) : (
    <Image
      alt=""
      className="size-12 shrink-0 rounded-full bg-muted object-cover object-top"
      height={48}
      onError={() => {
        setFailed(true);
      }}
      referrerPolicy="no-referrer"
      src={photo}
      width={48}
    />
  );
};

export const PersonCard = ({
  person,
  today,
}: {
  person: Person;
  today: string;
}) => {
  const t = useT();

  const { staff } = person;
  const role = [staff?.title, staff?.position].filter(Boolean).join(', ');

  return (
    <section
      aria-label={person.name}
      className={CARD}
      data-testid="widget-person"
    >
      <div className="flex gap-3 px-3 py-3">
        <Avatar
          name={person.name}
          photo={staff?.photo}
        />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium leading-snug">{person.name}</p>
          {role === '' ? null : (
            <p className="text-xs text-muted-foreground">{role}</p>
          )}
          {staff?.institute === undefined ? null : (
            <p className="text-xs text-muted-foreground">{staff.institute}</p>
          )}
          {staff?.email === undefined && staff?.office === undefined ? null : (
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
              {staff.email === undefined ? null : (
                <a
                  className="inline-flex min-w-0 items-center gap-1 rounded-sm text-foreground/90 hover:underline pointer-coarse:min-h-7 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  href={`mailto:${staff.email}`}
                >
                  <Mail
                    aria-hidden="true"
                    className="size-3 shrink-0 text-muted-foreground"
                  />
                  <span className="min-w-0 break-all">{staff.email}</span>
                </a>
              )}
              {staff.office === undefined ? null : (
                <span className="inline-flex items-center gap-1 text-foreground/90">
                  <DoorOpen
                    aria-hidden="true"
                    className="size-3 text-muted-foreground"
                  />
                  <span className="sr-only">{t('widgets.office')}: </span>
                  {staff.office}
                </span>
              )}
            </div>
          )}
          <CardLinks
            className="mt-2"
            links={[
              { href: staff?.profile, label: t('widgets.profile') },
              { href: staff?.timetable, label: t('widgets.staffTimetable') },
            ]}
          />
        </div>
      </div>
      <Consultations
        person={person}
        today={today}
      />
    </section>
  );
};

const RoomFact = ({ label, value }: { label: string; value: string }) => (
  <div className="min-w-0">
    <dt className="text-[0.6875rem] text-muted-foreground">{label}</dt>
    <dd className="break-words text-sm font-medium">{value}</dd>
  </div>
);

const RoomCard = ({ room }: { room: Room }) => {
  const t = useT();

  return (
    <li className="flex min-w-0 flex-col p-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-base font-semibold">{room.name}</span>
        {room.kind === undefined ? null : (
          <span className="rounded bg-muted px-1.5 py-px text-[0.6875rem] font-medium text-foreground/80">
            {room.kind}
          </span>
        )}
      </div>
      {room.building === undefined &&
      room.floor === undefined &&
      room.capacity === undefined ? null : (
        <dl className="mt-2 grid max-w-sm grid-cols-3 gap-2">
          {room.building === undefined ? null : (
            <RoomFact
              label={t('widgets.building')}
              value={room.building}
            />
          )}
          {room.floor === undefined ? null : (
            <RoomFact
              label={t('widgets.floor')}
              value={room.floor === '0' ? t('widgets.groundFloor') : room.floor}
            />
          )}
          {room.capacity === undefined ? null : (
            <RoomFact
              label={t('widgets.capacity')}
              value={String(room.capacity)}
            />
          )}
        </dl>
      )}
      {room.directions === undefined ? null : (
        <p className="mt-2 flex gap-1.5 text-xs leading-relaxed text-muted-foreground">
          <Navigation
            aria-hidden="true"
            className="mt-0.5 size-3 shrink-0"
          />
          <span>
            <span className="sr-only">{t('widgets.directions')}: </span>
            {room.directions}
          </span>
        </p>
      )}
      <CardLinks
        className="mt-auto pt-2"
        links={[
          { href: room.timetable, label: t('widgets.roomTimetable') },
          { href: room.booking, label: t('widgets.roomBookings') },
        ]}
      />
    </li>
  );
};

// OpenStreetMap has no dark tiles: inverting them and turning the hues back keeps the colours.
const DARK_MAP =
  'dark:[filter:invert(1)_hue-rotate(180deg)_brightness(0.9)_contrast(0.85)]';

// On phones a live map catches the finger while scrolling, and its credits
// cover a good part of it.
const MapPicture = ({ building }: { building: Building }) => (
  <a
    // The same address is under the map or in the answer, as a named link.
    aria-hidden="true"
    className="relative block sm:hidden"
    href={googleMapsUrl(building)}
    rel="noreferrer"
    tabIndex={-1}
    target="_blank"
  >
    <img
      alt=""
      className={cn('h-36 w-full rounded-md object-cover', DARK_MAP)}
      height={240}
      loading="lazy"
      src={mapPictureUrl(building)}
      width={960}
    />
    <MapPin className="absolute bottom-1/2 left-1/2 size-8 -translate-x-1/2 fill-primary text-background" />
  </a>
);

const BuildingCard = ({
  building,
  compact = false,
}: {
  building: Building;
  compact?: boolean;
}) => {
  const t = useT();

  return (
    <li className="flex min-w-0 flex-col gap-2 p-3">
      <span className="text-sm font-semibold">{t(building.nameKey)}</span>
      <MapPicture building={building} />
      <iframe
        className={cn(
          compact ? 'h-36' : 'h-56',
          'w-full rounded-md max-sm:hidden',
          DARK_MAP,
        )}
        loading="lazy"
        referrerPolicy="no-referrer"
        // eslint-disable-next-line @eslint-react/dom-no-unsafe-iframe-sandbox -- OpenStreetMap is cross-origin, so it cannot lift the sandbox, and it refuses tiles without its own origin.
        sandbox="allow-scripts allow-same-origin allow-popups"
        src={embedMapUrl(building, compact)}
        title={`${t('widgets.mapOf')} ${t(building.nameKey)}`}
      />
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
        <ExternalLinkText
          href={googleMapsUrl(building)}
          label={t('widgets.openInGoogleMaps')}
        />
        <a
          className="inline-flex items-center text-xs text-muted-foreground hover:underline pointer-coarse:min-h-7 sm:hidden"
          href="https://www.openstreetmap.org/copyright"
          rel="noreferrer"
          target="_blank"
        >
          © OpenStreetMap
        </a>
      </div>
    </li>
  );
};

// The rooms and, under them, a map of each building they are in.
export const RoomCards = ({
  buildings,
  rooms,
}: {
  buildings: readonly Building[];
  rooms: readonly Room[];
}) => {
  const t = useT();

  return (
    <TitledCard
      icon={MapPin}
      label={t('widgets.rooms')}
      testId="widget-rooms"
    >
      <ul className={cardGrid(rooms.length)}>
        {rooms.map((room) => (
          <RoomCard
            key={room.name}
            room={room}
          />
        ))}
      </ul>
      {buildings.length === 0 ? null : (
        <ul
          className={cn(
            'border-t border-border/60',
            cardGrid(buildings.length),
          )}
        >
          {buildings.map((building) => (
            <BuildingCard
              building={building}
              compact
              key={building.code}
            />
          ))}
        </ul>
      )}
    </TitledCard>
  );
};

export const BuildingCards = ({
  buildings,
}: {
  buildings: readonly Building[];
}) => {
  const t = useT();

  return (
    <TitledCard
      icon={MapIcon}
      label={t('widgets.buildings')}
      testId="widget-buildings"
    >
      <ul className={cardGrid(buildings.length)}>
        {buildings.map((building) => (
          <BuildingCard
            building={building}
            key={building.code}
          />
        ))}
      </ul>
    </TitledCard>
  );
};

const progressText = (t: Translate, progress: SemesterProgress): string => {
  if (progress.kind === 'finished') {
    return t('widgets.semester.finished');
  }

  if (progress.kind === 'upcoming') {
    return fill(t('widgets.semester.startsIn'), {
      days: daysText(t, progress.days),
    });
  }

  return fill(t('widgets.semester.progress'), {
    days: daysText(t, progress.daysLeft),
    week: String(progress.week),
    weeks: String(progress.weeks),
  });
};

export const SemesterCard = ({
  semester,
  today,
}: {
  semester: Semester;
  today: string;
}) => {
  const t = useT();

  const progress = semesterProgress(semester, today);
  const label = semesterLabel(t, semester);
  const percent = progress.kind === 'upcoming' ? 0 : progress.percent;
  const enrollmentStart = formatDocumentDate(semester.enrollmentStart);
  const enrollmentEnd = formatDocumentDate(semester.enrollmentEnd);

  return (
    <section
      aria-label={label}
      className={CARD}
      data-testid="widget-semester"
    >
      <header className="flex flex-wrap items-center justify-between gap-2 px-3 pt-2.5">
        <span className="flex min-w-0 items-center gap-2">
          <CalendarRange
            aria-hidden="true"
            className="size-4 shrink-0 text-muted-foreground"
          />
          <span className="min-w-0">
            <span className="block text-sm font-medium">{label}</span>
            <span className="block text-xs tabular-nums text-muted-foreground">
              {formatDocumentDate(semester.start)} –{' '}
              {formatDocumentDate(semester.end)}
            </span>
          </span>
        </span>
        <CalendarButton
          onClick={() => {
            downloadCalendar(
              semesterCalendar(t, semester),
              'semestar-finki.ics',
            );
          }}
          title={t('widgets.semesterCalendarHint')}
        />
      </header>
      <div className="px-3 pb-3 pt-2.5">
        <progress
          aria-label={progressText(t, progress)}
          className="block h-1.5 w-full appearance-none overflow-hidden rounded-full bg-muted [&::-moz-progress-bar]:bg-primary [&::-webkit-progress-bar]:bg-muted [&::-webkit-progress-value]:rounded-full [&::-webkit-progress-value]:bg-primary"
          max={100}
          value={percent}
        />
        <p className="mt-1.5 text-xs text-muted-foreground">
          {progressText(t, progress)}
        </p>
        {enrollmentStart === null || enrollmentEnd === null ? null : (
          <p className="mt-1 flex items-center gap-1.5 text-xs text-muted-foreground">
            <UsersRound
              aria-hidden="true"
              className="size-3"
            />
            {t('widgets.semester.enrollment')}: {enrollmentStart} –{' '}
            {enrollmentEnd}
          </p>
        )}
      </div>
    </section>
  );
};
