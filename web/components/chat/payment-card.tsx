import { ExternalLink, Wallet } from 'lucide-react';

import type { ShownPayment } from '@/lib/widgets';

import { SectionTitle } from '@/components/chat/info-cards';
import { t } from '@/lib/i18n';

const AMOUNT = new Intl.NumberFormat('mk-MK', { maximumFractionDigits: 2 });

const denars = (amount: number): string =>
  `${AMOUNT.format(amount)} ${t('widgets.payment.denars')}`;

const Fact = ({ label, value }: { label: string; value: string }) => (
  <div className="min-w-0">
    <dt className="text-[11px] text-muted-foreground">{label}</dt>
    <dd className="text-sm font-medium break-words tabular-nums">{value}</dd>
  </div>
);

const Amount = ({ payment }: { payment: ShownPayment }) => {
  const amount =
    payment.perItem ??
    (payment.amount === undefined ? undefined : denars(payment.amount));

  return (
    <>
      {amount === undefined ? null : (
        <p className="text-lg font-semibold tabular-nums">{amount}</p>
      )}
      {payment.amountNote === undefined ? null : (
        <p className="text-xs text-muted-foreground">{payment.amountNote}</p>
      )}
      {payment.variants === undefined ? null : (
        <ul className="mt-1 text-sm">
          {payment.variants.map((variant, index) => (
            <li
              className="flex justify-between gap-3"
              // Two variants may share a label.
              // eslint-disable-next-line @eslint-react/no-array-index-key -- the list never reorders.
              key={`${index}-${variant.label}`}
            >
              <span>{variant.label}</span>
              {variant.amount === undefined ? null : (
                <span className="font-medium tabular-nums">
                  {denars(variant.amount)}
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
    </>
  );
};

const PaymentCard = ({ payment }: { payment: ShownPayment }) => {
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
      className="flex min-w-0 flex-col gap-1 rounded-lg border border-border/70 bg-muted/20 p-3"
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
      <dl className="mt-2 grid gap-2 sm:grid-cols-2">
        {facts.map((fact) => (
          <Fact
            key={fact.label}
            label={fact.label}
            value={fact.value}
          />
        ))}
      </dl>
      <a
        className="mt-2 inline-flex w-fit items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none pointer-coarse:min-h-11"
        href={payment.url}
        rel="noopener noreferrer"
        target="_blank"
      >
        {t('widgets.payment.fill')}
        <ExternalLink
          aria-hidden="true"
          className="size-3.5"
        />
      </a>
    </li>
  );
};

export const PaymentCards = ({
  payments,
}: {
  payments: readonly ShownPayment[];
}) => (
  <section
    aria-label={t('widgets.payments')}
    data-testid="widget-payments"
  >
    <SectionTitle
      icon={Wallet}
      label={t('widgets.payments')}
    />
    <ul className={`grid gap-2 ${payments.length > 1 ? 'sm:grid-cols-2' : ''}`}>
      {payments.map((payment) => (
        <PaymentCard
          key={payment.url}
          payment={payment}
        />
      ))}
    </ul>
  </section>
);
