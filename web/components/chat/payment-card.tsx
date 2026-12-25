import {
  Check,
  ChevronDown,
  Copy,
  ExternalLink,
  Wallet,
  X,
} from 'lucide-react';
import { useEffect, useId, useState } from 'react';

import type { ShownPayment } from '@/lib/widgets';

import { TitledCard } from '@/components/chat/info-cards';
import { Button } from '@/components/ui/button';
import { Reveal } from '@/components/ui/reveal';
import { cardGrid } from '@/lib/card-grid';
import { denars } from '@/lib/denars';
import { t } from '@/lib/i18n';
import { cn } from '@/lib/utils';

const COPIED_MS = 1_500;
const CODE = /^[\dA-Z]+$/u;
const ACCOUNT = /(?<!\d)\d{15}(?!\d)/u;

// What a payment form takes: the account without its bank, or the code itself.
const copyValue = (value: string): string | undefined =>
  CODE.test(value) ? value : ACCOUNT.exec(value)?.[0];

const CopyFact = ({ label, value }: { label: string; value: string }) => {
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
      <dt className="text-[11px] text-muted-foreground">{label}</dt>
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
                {denars(variant.amount)}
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

const Amount = ({ payment }: { payment: ShownPayment }) => {
  // With variants, the price per item comes on top of theirs.
  const extra = payment.variants === undefined ? undefined : payment.perItem;
  const amount =
    (extra === undefined ? payment.perItem : undefined) ??
    (payment.amount === undefined || !samePrice(payment)
      ? undefined
      : denars(payment.amount));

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

// On a phone the accounts and codes wait behind a button: the order page already
// fills them in, and two fees would take more than a screen.
const PaymentCard = ({ payment }: { payment: ShownPayment }) => {
  const [expanded, setExpanded] = useState(false);
  const factsId = useId();
  const facts = [
    { label: t('widgets.payment.payee'), value: payment.payee },
    { label: t('widgets.payment.account'), value: payment.account },
    { label: t('widgets.payment.revenueCode'), value: payment.revenueCode },
    { label: t('widgets.payment.programme'), value: payment.programme },
    { label: t('widgets.payment.purposeCode'), value: payment.purposeCode },
  ].filter(
    (fact): fact is { label: string; value: string } =>
      fact.value !== undefined,
  );

  return (
    <li
      aria-label={payment.title}
      className="flex min-w-0 flex-col gap-1 p-3"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-base font-semibold">{payment.title}</span>
        {payment.when === undefined ? null : (
          <span className="rounded bg-muted px-1.5 py-px text-[11px] font-medium text-foreground/80">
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
        <dl
          className="mt-2 grid gap-2 sm:grid-cols-2"
          id={factsId}
        >
          {facts.map((fact) => (
            <Fact
              key={fact.label}
              label={fact.label}
              value={fact.value}
            />
          ))}
        </dl>
      </Reveal>
    </li>
  );
};

export const PaymentCards = ({
  payments,
}: {
  payments: readonly ShownPayment[];
}) => (
  <TitledCard
    icon={Wallet}
    label={t('widgets.payments')}
    testId="widget-payments"
  >
    <ul className={cardGrid(payments.length)}>
      {payments.map((payment) => (
        <PaymentCard
          key={payment.url}
          payment={payment}
        />
      ))}
    </ul>
  </TitledCard>
);
