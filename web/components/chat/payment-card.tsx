import {
  Check,
  ChevronDown,
  Copy,
  ExternalLink,
  Wallet,
  X,
} from 'lucide-react';
import { useEffect, useId, useState } from 'react';

import type { PaymentVariant, ShownPayment } from '@/lib/widgets';

import { TitledCard } from '@/components/chat/info-cards';
import { Button } from '@/components/ui/button';
import { Reveal } from '@/components/ui/reveal';
import { cardGrid } from '@/lib/card-grid';
import { denars } from '@/lib/denars';
import { isSingular, type Language, type Translate } from '@/lib/i18n';
import { feeName, feeText } from '@/lib/locales/fee-names';
import { useLanguage, useT } from '@/lib/use-language';
import { cn } from '@/lib/utils';

const COPIED_MS = 1_500;
const CODE = /^[\dA-Z]+$/u;
const ACCOUNT = /(?<!\d)\d{15}(?!\d)/u;

// What a payment form takes: the account without its bank, or the code itself.
const copyValue = (value: string): string | undefined =>
  CODE.test(value) ? value : ACCOUNT.exec(value)?.[0];

const CopyFact = ({ label, value }: { label: string; value: string }) => {
  const t = useT();

  const [state, setState] = useState<'copied' | 'failed' | 'idle'>('idle');

  useEffect(() => {
    const timer = setTimeout(() => {
      setState('idle');
    }, COPIED_MS);
    return () => {
      clearTimeout(timer);
    };
  }, [state]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setState('copied');
    } catch {
      setState('failed');
    }
  };
  const Icon = { copied: Check, failed: X, idle: Copy }[state];
  const feedback = {
    copied: t('actions.copied'),
    failed: t('committee.copyFailed'),
    idle: null,
  }[state];

  return (
    <>
      <button
        aria-label={`${t('actions.copy')}: ${label}`}
        className="relative ml-1.5 inline-flex rounded p-0.5 align-middle text-muted-foreground transition-colors after:absolute after:-inset-1 after:content-[''] hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none pointer-coarse:after:-inset-3"
        onClick={() => {
          void copy();
        }}
        title={t('actions.copy')}
        type="button"
      >
        <Icon
          aria-hidden="true"
          className={cn(
            'size-3.5',
            state === 'copied' && 'text-primary',
            state === 'failed' && 'text-destructive',
          )}
        />
      </button>
      <output
        className={cn(
          'text-xs font-normal text-destructive',
          state === 'failed' ? 'ml-1' : 'sr-only',
        )}
      >
        {feedback}
      </output>
    </>
  );
};

const Fact = ({ label, value }: { label: string; value: string }) => {
  const copyable = copyValue(value);

  return (
    <div className="min-w-0">
      <dt className="text-[0.6875rem] text-muted-foreground">{label}</dt>
      <dd className="text-sm font-medium break-words tabular-nums">
        {value}
        {copyable === undefined ? null : (
          <CopyFact
            label={label}
            value={copyable}
          />
        )}
      </dd>
    </div>
  );
};

// One price for the whole fee; variants that differ each show their own.
const samePrice = ({ amount, variants = [] }: ShownPayment): boolean =>
  variants.every(
    (variant) => variant.amount === undefined || variant.amount === amount,
  );

// The variants the answer talks about come first; two or more others wait
// behind a button.
const Variants = ({ payment }: { payment: ShownPayment }) => {
  const t = useT();

  const [showAll, setShowAll] = useState(false);
  const listId = useId();
  const all = payment.variants ?? [];
  // The order page also has a choice for typing an own amount.
  const priced = all.filter((variant) => variant.amount !== undefined);
  const variants = priced.length > 0 ? priced : all;
  const named = variants.filter((variant) =>
    payment.named.includes(variant.label),
  );
  const others = variants.filter(
    (variant) => !payment.named.includes(variant.label),
  );
  const collapsible = named.length > 0 && others.length > 1;
  const shown = collapsible && !showAll ? named : [...named, ...others];

  return (
    <>
      <ul
        className="mt-1 text-sm"
        id={listId}
      >
        {shown.map((variant, index) => (
          <li
            className={cn(
              'flex justify-between gap-3',
              collapsible &&
                index >= named.length &&
                'motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-300',
            )}
            // Two variants may share a label.
            // eslint-disable-next-line @eslint-react/no-array-index-key -- the named ones stay first.
            key={`${index}-${variant.label}`}
          >
            <span>{variant.label}</span>
            {variant.amount === undefined || samePrice(payment) ? null : (
              <span className="shrink-0 font-medium tabular-nums">
                {denars(t, variant.amount)}
              </span>
            )}
          </li>
        ))}
      </ul>
      {collapsible ? (
        <Button
          aria-controls={listId}
          aria-expanded={showAll}
          className="min-h-11 w-fit px-0 text-xs sm:pointer-fine:min-h-8"
          onClick={() => {
            setShowAll(!showAll);
          }}
          size="sm"
          type="button"
          variant="link"
        >
          {showAll
            ? t('widgets.showLess')
            : `${t('widgets.showAll')} (${String(variants.length)})`}
        </Button>
      ) : null}
    </>
  );
};

// With variants, the price per item comes on top of theirs.
const extraPrice = (payment: ShownPayment): string | undefined =>
  payment.variants === undefined ? undefined : payment.perItem;

// Its names and notes in the reader's language. The data has them in Macedonian,
// which the choice of cards needs.
const translated = (
  t: Translate,
  language: Language,
  payment: ShownPayment,
): ShownPayment => {
  const label = ({ credits, label: name }: PaymentVariant): string => {
    if (credits === undefined) {
      return feeName(language, name);
    }

    const word = isSingular(t, credits)
      ? 'widgets.payment.credit'
      : 'widgets.payment.credits';

    return `${feeName(language, name)}, ${String(credits)} ${t(word)}`;
  };
  const { amountNote, named, perItem, title, variants, when } = payment;

  return {
    ...payment,
    ...(amountNote !== undefined && {
      amountNote: feeText(language, amountNote),
    }),
    named: (variants ?? [])
      .filter((variant) => named.includes(variant.label))
      .map((variant) => label(variant)),
    ...(perItem !== undefined && { perItem: feeText(language, perItem) }),
    title: feeName(language, title),
    ...(variants !== undefined && {
      variants: variants.map((variant) => ({
        ...variant,
        label: label(variant),
      })),
    }),
    ...(when !== undefined && { when: feeText(language, when) }),
  };
};

// The one price of the fee, if it has one.
const price = (t: Translate, payment: ShownPayment): string | undefined =>
  (payment.variants === undefined ? payment.perItem : undefined) ??
  (payment.amount === undefined || !samePrice(payment)
    ? undefined
    : denars(t, payment.amount));

const Amount = ({ payment }: { payment: ShownPayment }) => {
  const t = useT();

  const extra = extraPrice(payment);
  const amount = price(t, payment);

  return (
    <>
      {amount === undefined ? null : (
        <p className="text-lg font-semibold tabular-nums">{amount}</p>
      )}
      {payment.amountNote === undefined ? null : (
        <p className="text-xs text-muted-foreground">{payment.amountNote}</p>
      )}
      {payment.variants === undefined ? null : <Variants payment={payment} />}
      {extra === undefined ? null : <p className="text-sm">+ {extra}</p>}
    </>
  );
};

type OrderFact = { label: string; value: string };

const orderFacts = (t: Translate, payment: ShownPayment): OrderFact[] =>
  [
    { label: t('widgets.payment.payee'), value: payment.payee },
    { label: t('widgets.payment.account'), value: payment.account },
    { label: t('widgets.payment.revenueCode'), value: payment.revenueCode },
    { label: t('widgets.payment.programme'), value: payment.programme },
    { label: t('widgets.payment.purposeCode'), value: payment.purposeCode },
  ].filter((fact): fact is OrderFact => fact.value !== undefined);

const Facts = ({ facts, id }: { facts: readonly OrderFact[]; id?: string }) => (
  <dl
    className="mt-2 grid gap-2 sm:grid-cols-2"
    id={id}
  >
    {facts.map((fact) => (
      <Fact
        key={fact.label}
        label={fact.label}
        value={fact.value}
      />
    ))}
  </dl>
);

// On a phone the accounts and codes wait behind a button: the order page already
// fills them in, and two fees would take more than a screen.
const PaymentCard = ({ payment }: { payment: ShownPayment }) => {
  const t = useT();

  const [expanded, setExpanded] = useState(false);
  const factsId = useId();
  const facts = orderFacts(t, payment);

  return (
    <li
      aria-label={payment.title}
      className="flex min-w-0 flex-col gap-1 p-3"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-base font-semibold">{payment.title}</span>
        {payment.when === undefined ? null : (
          <span className="rounded bg-muted px-1.5 py-px text-[0.6875rem] font-medium text-foreground/80">
            {payment.when}
          </span>
        )}
      </div>
      <Amount payment={payment} />
      <div className="mt-2 flex flex-wrap items-center gap-2 sm:order-last">
        <a
          className="inline-flex w-fit items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none pointer-coarse:min-h-11"
          href={payment.orderUrl}
          rel="noopener noreferrer"
          target="_blank"
        >
          {t('widgets.payment.fill')}
          <ExternalLink
            aria-hidden="true"
            className="size-3.5"
          />
        </a>
        {facts.length === 0 ? null : (
          <Button
            aria-controls={factsId}
            aria-expanded={expanded}
            className="min-h-11 sm:hidden"
            onClick={() => {
              setExpanded(!expanded);
            }}
            size="sm"
            type="button"
            variant="ghost"
          >
            {t('widgets.payment.details')}
            <ChevronDown
              aria-hidden="true"
              className={cn('transition-transform', expanded && 'rotate-180')}
            />
          </Button>
        )}
      </div>
      <Reveal open={expanded}>
        <Facts
          facts={facts}
          id={factsId}
        />
      </Reveal>
    </li>
  );
};

// One of several fees: its name and price, and the rest on a tap.
const PaymentRow = ({ payment }: { payment: ShownPayment }) => {
  const t = useT();

  const [expanded, setExpanded] = useState(false);
  const detailsId = useId();
  const pricedVariants = !samePrice(payment);
  const amount = price(t, payment);
  const extra = extraPrice(payment);
  // The variant the order opens on, when the variants are not listed.
  const chosen =
    pricedVariants || payment.orderUrl === payment.url
      ? undefined
      : payment.named[0];
  const when = [chosen, payment.when]
    .filter((part) => part !== undefined)
    .join(' · ');

  return (
    <li
      aria-label={payment.title}
      className="min-w-0 px-3 py-2"
    >
      {/* With larger text the link goes below the title instead of over it. */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <button
          aria-controls={detailsId}
          aria-expanded={expanded}
          className="flex min-h-11 min-w-0 flex-[1_1_7.5rem] items-center gap-2 rounded-md text-left focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
          onClick={() => {
            setExpanded(!expanded);
          }}
          type="button"
        >
          <ChevronDown
            aria-hidden="true"
            className={cn(
              'size-4 shrink-0 text-muted-foreground transition-transform',
              expanded && 'rotate-180',
            )}
          />
          <span className="min-w-0">
            <span className="block text-sm font-semibold">{payment.title}</span>
            <span className="flex flex-col sm:flex-row sm:items-baseline sm:gap-2">
              {amount === undefined ? null : (
                <span className="text-sm tabular-nums">{amount}</span>
              )}
              {when === '' ? null : (
                <span className="text-xs text-muted-foreground">{when}</span>
              )}
            </span>
            {amount === undefined && payment.amountNote !== undefined ? (
              <span className="block text-xs text-muted-foreground">
                {payment.amountNote}
              </span>
            ) : null}
          </span>
        </button>
        <Button
          asChild
          className="ml-auto shrink-0 pointer-coarse:min-h-11"
          size="sm"
          variant="outline"
        >
          <a
            aria-label={`${t('widgets.payment.fill')}: ${payment.title}`}
            href={payment.orderUrl}
            rel="noopener noreferrer"
            target="_blank"
          >
            {t('widgets.payment.fillShort')}
            <ExternalLink
              aria-hidden="true"
              className="size-3.5"
            />
          </a>
        </Button>
      </div>
      {pricedVariants ? (
        <div className="pl-6">
          <Variants payment={payment} />
        </div>
      ) : null}
      {extra === undefined ? null : <p className="pl-6 text-sm">+ {extra}</p>}
      <div
        className="pl-6"
        id={detailsId}
      >
        {expanded ? (
          <div className="pb-1 motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-300">
            {amount === undefined || payment.amountNote === undefined ? null : (
              <p className="text-xs text-muted-foreground">
                {payment.amountNote}
              </p>
            )}
            {pricedVariants || payment.variants === undefined ? null : (
              <Variants payment={payment} />
            )}
            <Facts facts={orderFacts(t, payment)} />
          </div>
        ) : null}
      </div>
    </li>
  );
};

// More fees than this take more than a screen as cards.
const MAX_CARDS = 2;

export const PaymentCards = ({
  payments,
}: {
  payments: readonly ShownPayment[];
}) => {
  const t = useT();
  const language = useLanguage();
  const shown = payments.map((payment) => translated(t, language, payment));

  return (
    <TitledCard
      icon={Wallet}
      label={t('widgets.payments')}
      testId="widget-payments"
    >
      {payments.length > MAX_CARDS ? (
        <ul className="divide-y divide-border">
          {shown.map((payment) => (
            <PaymentRow
              key={payment.url}
              payment={payment}
            />
          ))}
        </ul>
      ) : (
        <ul className={cardGrid(payments.length)}>
          {shown.map((payment) => (
            <PaymentCard
              key={payment.url}
              payment={payment}
            />
          ))}
        </ul>
      )}
    </TitledCard>
  );
};
