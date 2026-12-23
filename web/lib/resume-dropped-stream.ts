import type { UIMessageChunk } from 'ai';

const RETRY_DELAYS_MS = [500, 1_000, 2_000, 4_000, 8_000, 15_000] as const;

type ChunkStream = ReadableStream<UIMessageChunk>;

// The connection dropped and the answer is no longer streaming, so it is
// finished: the saved conversation has it.
export class AnswerNoLongerStreamingError extends Error {
  constructor(options?: ErrorOptions) {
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

const skip = async (
  reader: ReadableStreamDefaultReader<UIMessageChunk>,
  count: number,
): Promise<void> => {
  for (let index = 0; index < count; index += 1) {
    const { done } = await reader.read();
    if (done) {
      return;
    }
  }
};

type ResumableReaderOptions = {
  readonly isStopped: () => boolean;
  readonly reconnect: () => Promise<ChunkStream | null>;
  readonly signal: AbortSignal | undefined;
  readonly stream: ChunkStream;
};

// Reads a chat answer, reconnecting when the connection drops: the server keeps
// writing it and replays it from its first chunk.
export class ResumableReader {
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
      this.received += 1;
      return result;
    } catch (error) {
      if (!isConnectionLoss(error) || this.options.isStopped()) {
        throw error;
      }
      await this.resume(error);
      return this.read();
    }
  }

  private async resume(cause: unknown): Promise<void> {
    const { isStopped, reconnect, signal } = this.options;

    for (const ms of RETRY_DELAYS_MS) {
      await online(signal);
      await delay(ms, signal);
      if (isStopped()) {
        break;
      }
      try {
        const stream = await reconnect();
        if (stream === null) {
          throw new AnswerNoLongerStreamingError({ cause });
        }
        const reader = stream.getReader();
        await skip(reader, this.received);
        this.reader = reader;
        return;
      } catch (error) {
        if (!isConnectionLoss(error)) {
          throw error;
        }
      }
    }

    throw cause;
  }
}
