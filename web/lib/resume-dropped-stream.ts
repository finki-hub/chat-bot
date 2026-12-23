import type { UIMessageChunk } from 'ai';

const RETRY_DELAYS_MS = [500, 1_000, 2_000, 4_000, 8_000, 15_000] as const;

type ChunkStream = ReadableStream<UIMessageChunk>;

// The connection dropped and the answer is no longer streaming, so it is
// finished: the saved conversation has it.
export class AnswerNoLongerStreamingError extends Error {
  constructor(
    readonly responseId: string | undefined,
    options?: ErrorOptions,
  ) {
    super('The dropped answer is no longer streaming', options);
    this.name = 'AnswerNoLongerStreamingError';
  }
}

// Browsers report a lost connection as a TypeError.
const isConnectionLoss = (error: unknown): boolean =>
  error instanceof TypeError;

const waitFor = async (
  subscribe: (done: () => void) => () => void,
  signal: AbortSignal | undefined,
): Promise<void> => {
  await new Promise<void>((resolve) => {
    const cleanup: Array<() => void> = [];
    const done = (): void => {
      for (const run of cleanup) {
        run();
      }
      resolve();
    };
    cleanup.push(subscribe(done), () => {
      signal?.removeEventListener('abort', done);
    });
    signal?.addEventListener('abort', done, { once: true });
  });
};

const delay = (ms: number, signal: AbortSignal | undefined): Promise<void> =>
  waitFor((done) => {
    const timer = setTimeout(done, ms);
    return () => {
      clearTimeout(timer);
    };
  }, signal);

const online = async (signal: AbortSignal | undefined): Promise<void> => {
  if (navigator.onLine) {
    return;
  }
  await waitFor((done) => {
    addEventListener('online', done, { once: true });
    return () => {
      removeEventListener('online', done);
    };
  }, signal);
};

// A refused request (stopped, signed out) stays refused; a server that is
// restarting answers again soon.
const isTemporary = (error: unknown): boolean => {
  if (error instanceof AnswerNoLongerStreamingError) {
    return false;
  }
  const status: unknown =
    error instanceof Error && 'statusCode' in error
      ? error.statusCode
      : undefined;
  return typeof status !== 'number' || status >= 500 || status === 429;
};

type ResumableReaderOptions = {
  readonly isStopped: () => boolean;
  readonly reconnect: () => Promise<ChunkStream | null>;
  readonly responseId: () => string | undefined;
  readonly signal: AbortSignal | undefined;
  readonly stream: ChunkStream;
};

// Reads a chat answer, reconnecting when the connection drops: the server keeps
// writing it and replays it from its first chunk.
export class ResumableReader {
  private attempt = 0;

  private ended = false;

  // Identifies the answer: a replay that starts differently is another one.
  private first: string | undefined;

  private reader: ReadableStreamDefaultReader<UIMessageChunk>;

  private received = 0;

  constructor(private readonly options: ResumableReaderOptions) {
    this.reader = options.stream.getReader();
  }

  async cancel(): Promise<void> {
    await this.reader.cancel();
  }

  async read(): Promise<ReadableStreamReadResult<UIMessageChunk>> {
    try {
      const result = await this.reader.read();
      if (!result.done) {
        this.first ??= JSON.stringify(result.value);
        this.received += 1;
        this.attempt = 0;
        this.ended = result.value.type === 'finish';
      }
      return result;
    } catch (error) {
      if (!isConnectionLoss(error)) {
        throw error;
      }
      if (this.ended) {
        return { done: true, value: undefined };
      }
      if (this.options.isStopped()) {
        throw error;
      }
      await this.resume(error);
      return this.read();
    }
  }

  private async resume(cause: unknown): Promise<void> {
    const { isStopped, reconnect, signal } = this.options;

    for (;;) {
      const ms = RETRY_DELAYS_MS[this.attempt];
      this.attempt += 1;
      await online(signal);
      await delay(ms ?? 0, signal);
      if (ms === undefined || isStopped()) {
        throw cause;
      }
      try {
        const stream = await reconnect();
        if (stream === null) {
          throw new AnswerNoLongerStreamingError(this.options.responseId());
        }
        this.reader = await this.skipReceived(stream);
        return;
      } catch (error) {
        if (!isTemporary(error)) {
          throw error;
        }
      }
    }
  }

  private async skipReceived(
    stream: ChunkStream,
  ): Promise<ReadableStreamDefaultReader<UIMessageChunk>> {
    const reader = stream.getReader();
    for (let index = 0; index < this.received; index += 1) {
      const { done, value } = await reader.read();
      if (done || (index === 0 && JSON.stringify(value) !== this.first)) {
        await reader.cancel();
        throw new AnswerNoLongerStreamingError(this.options.responseId());
      }
    }
    return reader;
  }
}
