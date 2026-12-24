"use client";

import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { t } from "@/lib/i18n";
import { isTrustedLinkUrl } from "@/lib/trusted-links";
import { cn } from "@/lib/utils";
import { cjk } from "@streamdown/cjk";
import { code } from "@streamdown/code";
import { math } from "@streamdown/math";
import { mermaid } from "@streamdown/mermaid";
import type { UIMessage } from "ai";
import type {
  ComponentProps,
  HTMLAttributes,
  MouseEvent,
  ReactNode,
} from "react";
import { memo, useMemo, useState } from "react";
import { Streamdown, defaultRemarkPlugins } from "streamdown";

export type MessageProps = HTMLAttributes<HTMLDivElement> & {
  from: UIMessage["role"];
};

export const Message = ({ className, from, ...props }: MessageProps) => (
  <div
    className={cn(
      "group flex w-full flex-col gap-2",
      from === "user"
        ? "is-user ml-auto max-w-[85%] items-end"
        : "is-assistant max-w-full",
      className
    )}
    {...props}
  />
);

export type MessageContentProps = HTMLAttributes<HTMLDivElement>;

export const MessageContent = ({
  children,
  className,
  ...props
}: MessageContentProps) => (
  <div
    className={cn(
      "is-user:dark flex w-fit min-w-0 max-w-full flex-col gap-2 overflow-hidden text-sm leading-relaxed",
      "group-[.is-user]:ml-auto group-[.is-user]:rounded-2xl group-[.is-user]:rounded-br-md group-[.is-user]:bg-secondary group-[.is-user]:px-4 group-[.is-user]:py-2.5 group-[.is-user]:text-foreground group-[.is-user]:shadow-sm",
      "group-[.is-assistant]:text-foreground",
      className
    )}
    {...props}
  >
    {children}
  </div>
);

export type MessageResponseProps = ComponentProps<typeof Streamdown>;

const streamdownPlugins = { cjk, code, math, mermaid };

type MarkdownNode = {
  children?: unknown;
  type?: unknown;
  url?: unknown;
};

const urlSchemePattern = /^[a-z][a-z\d+.-]*:/iu;
const domainUrlPattern =
  /^(?:www\.)?(?:[a-z\d](?:[a-z\d-]{0,61}[a-z\d])?\.)+[a-z\d](?:[a-z\d-]{0,61}[a-z\d])?(?:[/?#].*)?$/iu;

const isMarkdownNode = (value: unknown): value is MarkdownNode =>
  typeof value === "object" && value !== null;

const normalizeMarkdownLinkTarget = (url: string): string => {
  if (
    urlSchemePattern.test(url) ||
    url.startsWith("#") ||
    url.startsWith("/") ||
    url.startsWith(".") ||
    !domainUrlPattern.test(url)
  ) {
    return url;
  }

  return `https://${url}`;
};

const normalizeMarkdownLinks = (node: unknown): void => {
  if (!isMarkdownNode(node)) {
    return;
  }

  if (node.type === "link" && typeof node.url === "string") {
    node.url = normalizeMarkdownLinkTarget(node.url);
  }

  if (Array.isArray(node.children)) {
    for (const child of node.children) {
      normalizeMarkdownLinks(child);
    }
  }
};

const normalizeGeneratedMarkdownLinks = () => normalizeMarkdownLinks;

export const messageRemarkPlugins = [
  ...Object.values(defaultRemarkPlugins),
  normalizeGeneratedMarkdownLinks,
] satisfies NonNullable<MessageResponseProps["remarkPlugins"]>;

const INCOMPLETE_LINK = "streamdown:incomplete-link";

// Streamdown draws links as buttons, which cannot wrap inside a sentence and
// have no "copy link" menu on phones. Sites outside the faculty ask first.
const AnswerLink = ({
  children,
  href,
}: {
  children?: ReactNode;
  href?: string | undefined;
}) => {
  const [confirming, setConfirming] = useState(false);
  const className = "wrap-anywhere font-medium text-primary underline";

  if (href === undefined || href === "" || href === INCOMPLETE_LINK) {
    return <span className={className}>{children}</span>;
  }

  const confirmFirst = (event: MouseEvent<HTMLAnchorElement>): void => {
    if (!isTrustedLinkUrl(href)) {
      event.preventDefault();
      setConfirming(true);
    }
  };

  return (
    <>
      <a
        className={cn(
          className,
          "rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        )}
        data-streamdown="link"
        href={href}
        onAuxClick={(event) => {
          // The middle button opens links too; the right one only its menu.
          if (event.button === 1) {
            confirmFirst(event);
          }
        }}
        onClick={confirmFirst}
        rel="noreferrer"
        target="_blank"
      >
        {children}
      </a>
      <ConfirmDialog
        confirmLabel={t("link.open")}
        description={
          <>
            {t("link.confirmDescription")}
            <span className="mt-2 block font-medium break-all text-foreground">
              {href}
            </span>
          </>
        }
        onConfirm={() => {
          window.open(href, "_blank", "noreferrer");
        }}
        onOpenChange={setConfirming}
        open={confirming}
        title={t("link.confirmTitle")}
      />
    </>
  );
};

// A web page or a shared chat could use an image to track the reader, so only
// its description is shown.
const imageText = ({ alt }: { alt?: string | undefined }) => <>{alt}</>;

// "2026. година" starts a list at 2026, whose marker is too wide for the space
// kept beside a list, so it goes inside the text.
const OrderedList = ({
  node: _node,
  start,
  ...props
}: ComponentProps<"ol"> & { node?: unknown }) => (
  <ol
    className="list-decimal whitespace-normal"
    data-streamdown="ordered-list"
    data-wide-marker={(start ?? 1) > 99 ? "" : undefined}
    start={start}
    {...props}
  />
);

export const MessageResponse = memo(
  ({ className, components, ...props }: MessageResponseProps) => {
    // Kept between renders, so a streaming answer redraws only its new blocks.
    const allComponents = useMemo(
      () => ({ a: AnswerLink, img: imageText, ol: OrderedList, ...components }),
      [components]
    );

    return (
    <Streamdown
      className={cn(
        "size-full [overflow-wrap:anywhere] text-pretty [&>*:first-child]:mt-0 [&>*:last-child]:mb-0",
        className
      )}
      plugins={streamdownPlugins}
      components={allComponents}
      remarkPlugins={messageRemarkPlugins}
      {...props}
    />
    );
  },
  (prevProps, nextProps) =>
    prevProps.children === nextProps.children &&
    nextProps.isAnimating === prevProps.isAnimating
);

MessageResponse.displayName = "MessageResponse";
