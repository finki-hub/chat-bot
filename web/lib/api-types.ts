import type { UIMessage } from 'ai';

import type { Language } from '@/lib/i18n';
import type { ChatWidget } from '@/lib/widgets';

export type CatalogProvider =
  'anthropic' | 'google' | 'ollama' | 'openai' | 'opencode-go' | 'openrouter';

export type CatalogSource = 'error' | 'live' | 'snapshot' | 'stale';

export type ChatCredentialProvider =
  'anthropic' | 'google' | 'ollama' | 'openai' | 'opencode-go' | 'openrouter';

export type ChatCredentialPublic = {
  readonly base_url: null | string;
  readonly created_at?: string;
  readonly has_api_key: boolean;
  readonly provider: ChatCredentialProvider;
  readonly updated_at?: string;
  readonly user_id: string;
};

export type ChatCredentialUpsert = {
  readonly apiKey: string;
  readonly baseUrl?: null | string;
  readonly provider: ChatCredentialProvider;
};

export type ChatInterface = 'discord' | 'web';

export type ChatRequestBody = {
  embeddings_model?: ModelId;
  inference_model?: ModelId;
  interface: ChatInterface;
  language?: Language;
  max_tokens?: number;
  messages: readonly ConversationTurn[];
  reasoning?: boolean;
  temperature?: number;
  top_p?: number;
  web_search?: boolean;
};

export type ChatSuggestionsClientPayload = {
  readonly answer: string;
  readonly providerModel?: ModelId;
  readonly question: string;
};

export type ChatSuggestionsResponse = {
  readonly suggestions: readonly string[];
};

export type ChatTitleClientPayload = {
  readonly messages: readonly ConversationTurn[];
  readonly providerModel?: ModelId;
  readonly queryTransformModel?: ModelId;
};

export type ChatTitleRequestBody = {
  readonly messages: readonly ConversationTurn[];
  readonly provider_model?: ModelId;
  readonly query_transform_model?: ModelId;
  readonly user_id?: string;
};

export type ChatTitleResponse = {
  readonly title: string;
};

export type ConversationRole = 'assistant' | 'user';

export type ConversationTurn = {
  content: string;
  role: ConversationRole;
};

export type ModelAvailability = 'both' | 'byok' | 'sponsored' | 'unavailable';

export type ModelCatalog = {
  readonly models: readonly ModelDescriptor[];
  readonly source: CatalogSource;
  readonly version: 1;
};

// `provider` is a `CatalogProvider` for typed catalogs; for legacy string[] responses
// it is a best-effort bucket inferred from the id, so it stays a plain string.
export type ModelDescriptor = {
  readonly availability?: ModelAvailability;
  readonly description?: string;
  readonly id: ModelId;
  readonly loaded?: boolean | null;
  readonly name: string;
  readonly provider: string;
  readonly sponsored_quota?: SponsoredQuota;
};

// eslint-disable-next-line sonarjs/redundant-type-aliases -- semantic alias for the public wire contract; consumers reference ModelId, not bare string
export type ModelId = string;

export type SponsoredQuota = {
  readonly limit: number;
  readonly remaining: number;
  readonly resets_at: string;
};

export const MAX_MESSAGES = 30;
// The chat API refuses longer turns. Enough for a pasted e-mail or announcement.
export const MAX_CHARS_PER_TURN = 4_000;

export type ChatErrorCode =
  | 'agent_error'
  | 'credential_required'
  | 'free_quota_exhausted'
  | 'free_tier_unavailable'
  | 'interrupted'
  | 'no_answer'
  | 'sponsored_request_in_progress';

// A user-facing error: the live transient `error` part, the persisted metadata, and
// the in-memory active error all share this shape (`code` is looser than ChatErrorCode
// because it also carries transport codes like 'network'/'pre_stream').
export type ErrorNotice = {
  code: string;
  message: string;
  resets_at?: string;
};

export type FeedbackAck = {
  feedback_type: FeedbackType;
  id: string;
  response_id: string;
};

export type FeedbackClientPayload = {
  readonly comment?: string;
  readonly feedbackType: FeedbackType;
  readonly reason?: FeedbackReason;
  readonly responseId: string;
};

export const FEEDBACK_REASONS = [
  'wrong',
  'outdated',
  'incomplete',
  'off_topic',
  'other',
] as const;

export type FeedbackReason = (typeof FEEDBACK_REASONS)[number];

export const FEEDBACK_COMMENT_MAX = 1_000;

export type FeedbackRetractionAck = {
  readonly feedback_type: null;
  readonly response_id: string;
};

export type FeedbackRetractionClientPayload = {
  readonly responseId: string;
};

export type FeedbackRetractionSchema = {
  readonly client: 'web';
  readonly response_id: string;
  readonly user_id: string;
};

export type FeedbackSchema = {
  answer_text?: string;
  channel_id?: string;
  client: 'web';
  client_ref?: string;
  comment?: string;
  embeddings_model?: string;
  feedback_type: FeedbackType;
  guild_id?: string;
  inference_model?: string;
  question_text?: string;
  reason?: FeedbackReason;
  response_id: string;
  user_id: string;
};
export type FeedbackSelection = FeedbackType | null;
export type FeedbackType = 'dislike' | 'like';

// Every field is optional: a `meta` frame carries only part of it (timing vs tokens),
// and not all providers report token usage.
export type MessageDiagnostics = {
  candidateCount?: null | number;
  cost?: { inputUsd: number; outputUsd: number; totalUsd: number };
  // Time the model spent over all its turns, tools excluded.
  modelMs?: null | number;
  modelTurns?: null | number;
  // The first text of the answer; unknown for answers stored before it was measured.
  serverFirstTextMs?: null | number;
  serverTotalMs?: null | number;
  // The first event of any kind, usually a tool call.
  serverTtftMs?: null | number;
  spans?: Record<string, number>;
  // Wall-clock before the answer: first thinking frame → first token.
  thinkingMs?: null | number;
  tokens?: {
    cached?: number;
    input: number;
    output: number;
    reasoning?: number;
    total: number;
  };
  tokensPerSecond?: null | number;
  tools?: ReadonlyArray<{ ms: number; name: string }>;
  topDistance?: null | number;
};

export type MyDataParts = {
  error: ErrorNotice;
  reset: Record<string, never>;
  status: StatusPart;
};

export type MyMetadata = {
  diagnostics?: MessageDiagnostics;
  // Persisted so the notice survives a refresh; the live `error` part is transient.
  error?: ErrorNotice;
  feedback?: FeedbackType;
  inferenceModel?: string;
  replacementMessageId?: string;
  responseId?: string;
  sources?: readonly RetrievedSource[];
  timing?: { totalMs: number; ttftMs: null | number };
  widgets?: readonly ChatWidget[];
};

export type MyUIMessage = UIMessage<MyMetadata, MyDataParts>;

export type ProtocolV2Event =
  | { data: Record<string, never>; event: 'done' }
  | { data: Record<string, never>; event: 'reset' }
  | {
      data: {
        code: ChatErrorCode;
        message: string;
        resets_at?: string;
      };
      event: 'error';
    }
  | {
      data: {
        cost?: { input_usd: number; output_usd: number; total_usd: number };
        timing?: {
          candidate_count: null | number;
          first_event_ms?: null | number;
          model_ms?: null | number;
          model_turns?: number;
          spans: Record<string, number>;
          thinking_ms: null | number;
          tokens_per_sec?: null | number;
          tools?: ReadonlyArray<{ ms: number; name: string; ok: boolean }>;
          top_distance: null | number;
          total_ms: null | number;
          ttft_ms: null | number;
        };
        tokens?: {
          cache_read?: number;
          input: number;
          output: number;
          reasoning?: number;
          total: number;
        };
      };
      event: 'meta';
    }
  | {
      data: {
        id: string;
        input: Record<string, unknown>;
        label: string;
        name: string;
      };
      event: 'tool_call';
    }
  | {
      data: { id: string; name: string; ok: boolean; summary: string };
      event: 'tool_result';
    }
  | {
      data: { label: string; stage?: string; state: string; tool?: string };
      event: 'status';
    }
  | {
      data: { sources: readonly ProtocolV2RetrievedSource[] };
      event: 'sources';
    }
  | { data: { text: string }; event: 'thinking' }
  | { data: { text: string }; event: 'token' };

export type ProtocolV2RetrievedSource = {
  readonly authority_url?: string;
  readonly chunk_index?: number;
  readonly current_status?: string;
  readonly document_date?: string;
  readonly id: string;
  readonly kind: RetrievedSourceKind;
  readonly last_verified?: string;
  readonly links?: readonly RetrievedSourceLink[];
  readonly ref?: number;
  readonly section?: string;
  readonly snippet?: string;
  readonly title: string;
};

export type RetrievedSource = {
  readonly authorityUrl?: string;
  readonly chunkIndex?: number;
  readonly currentStatus?: string;
  readonly documentDate?: string;
  readonly id: string;
  readonly kind: RetrievedSourceKind;
  readonly lastVerified?: string;
  readonly links?: readonly RetrievedSourceLink[];
  // Citation number the answer writes as `[N]`; set only for web answers.
  readonly ref?: number;
  readonly section?: string;
  readonly snippet?: string;
  readonly title: string;
};

export type RetrievedSourceKind = 'chunk' | 'faq' | 'web';

export type RetrievedSourceLink = {
  readonly label: string;
  readonly url: string;
};

export type StatusPart = { label: string; stage?: string; tool?: string };
