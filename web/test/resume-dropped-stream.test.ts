import type { UIMessageChunk } from 'ai';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ActiveChatRequest } from '@/lib/active-chat-request';
import { AnswerNoLongerStreamingError } from '@/lib/resume-dropped-stream';

type Reconnect = () => Promise<null | ReadableStream<UIMessageChunk>>;

const text = (delta: string): UIMessageChunk => ({
  delta,
  id: 't',
  type: 'text-delta',
});

const answer = (
  chunks: readonly UIMessageChunk[],
  ending?: Error,
): ReadableStream<UIMessageChunk> => {
  const left = [...chunks];
  return new ReadableStream({
    pull: (controller) => {
      const chunk = left.shift();
      if (chunk !== undefined) {
        controller.enqueue(chunk);
      } else if (ending === undefined) {
        controller.close();
      } else {
        controller.error(ending);
      }
    },
  });
};

const dropped = () => new TypeError('network error');

const read = async (
  first: ReadableStream<UIMessageChunk>,
  reconnect: Reconnect,
  signal?: AbortSignal,
) => {
  const active = new ActiveChatRequest('conversation');
  const stream = await active
    .transport({
      reconnectToStream: reconnect,
      sendMessages: () => Promise.resolve(first),
    })
    .sendMessages({
      abortSignal: signal,
      chatId: 'conversation',
      messageId: undefined,
      messages: [],
      trigger: 'submit-message',
    });
  const received: UIMessageChunk[] = await Array.fromAsync(stream);
  return received;
};

const status = (statusCode: number) =>
  Object.assign(new Error('failed'), { statusCode });

const failure = async (result: Promise<unknown>): Promise<unknown> => {
  try {
    await result;
    return null;
  } catch (error) {
    return error;
  }
};

describe('a dropped answer', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('continues from the replay without repeating chunks', async () => {
    const reconnect = vi
      .fn<Reconnect>()
      .mockRejectedValueOnce(dropped())
      .mockResolvedValueOnce(
        answer([text('a'), text('b'), text('c')], dropped()),
      )
      .mockResolvedValueOnce(
        answer([text('a'), text('b'), text('c'), text('d')]),
      );
    const result = read(answer([text('a'), text('b')], dropped()), reconnect);
    await vi.runAllTimersAsync();

    await expect(result).resolves.toStrictEqual(
      ['a', 'b', 'c', 'd'].map((delta) => text(delta)),
    );
    expect(reconnect).toHaveBeenCalledTimes(3);
  });

  it('waits until the browser is online', async () => {
    const onLine = vi.spyOn(navigator, 'onLine', 'get').mockReturnValue(false);
    const reconnect = vi
      .fn<Reconnect>()
      .mockResolvedValue(answer([text('a'), text('b')]));
    const result = read(answer([text('a')], dropped()), reconnect);
    await vi.advanceTimersByTimeAsync(600_000);

    expect(reconnect).not.toHaveBeenCalled();

    onLine.mockReturnValue(true);
    dispatchEvent(new Event('online'));
    await vi.runAllTimersAsync();

    await expect(result).resolves.toHaveLength(2);
  });

  it('says when the answer is no longer streaming', async () => {
    const error = failure(
      read(answer([text('a')], dropped()), () => Promise.resolve(null)),
    );
    await vi.runAllTimersAsync();

    await expect(error).resolves.toBeInstanceOf(AnswerNoLongerStreamingError);
  });

  it('gives up after its last attempt', async () => {
    const reconnect = vi.fn<Reconnect>().mockRejectedValue(dropped());
    const error = failure(read(answer([text('a')], dropped()), reconnect));
    await vi.runAllTimersAsync();

    await expect(error).resolves.toStrictEqual(dropped());
    expect(reconnect).toHaveBeenCalledTimes(6);
  });

  it('does not reconnect after a stop or another error', async () => {
    const reconnect = vi.fn<Reconnect>();
    const stopped = new AbortController();
    const afterStop = failure(
      read(answer([text('a')], dropped()), reconnect, stopped.signal),
    );
    await vi.advanceTimersByTimeAsync(100);
    stopped.abort();

    await expect(afterStop).resolves.toStrictEqual(dropped());
    await expect(
      failure(read(answer([text('a')], new Error('bad chunk')), reconnect)),
    ).resolves.toStrictEqual(new Error('bad chunk'));
    expect(reconnect).not.toHaveBeenCalled();
  });

  it('keeps trying while the server restarts, but not after a refusal', async () => {
    const reconnect = vi
      .fn<Reconnect>()
      .mockRejectedValueOnce(status(502))
      .mockResolvedValueOnce(answer([text('a'), text('b')]));
    const result = read(answer([text('a')], dropped()), reconnect);
    await vi.runAllTimersAsync();

    await expect(result).resolves.toHaveLength(2);

    const refused = vi.fn<Reconnect>().mockRejectedValue(status(404));
    const error = failure(read(answer([text('a')], dropped()), refused));
    await vi.runAllTimersAsync();

    await expect(error).resolves.toStrictEqual(status(404));
    expect(refused).toHaveBeenCalledOnce();
  });

  it('never continues with another answer', async () => {
    const error = failure(
      read(answer([text('a')], dropped()), () =>
        Promise.resolve(answer([text('x'), text('y')])),
      ),
    );
    await vi.runAllTimersAsync();

    await expect(error).resolves.toBeInstanceOf(AnswerNoLongerStreamingError);
  });

  it('ends normally when the connection drops after the answer', async () => {
    const reconnect = vi.fn<Reconnect>();

    await expect(
      read(answer([text('a'), { type: 'finish' }], dropped()), reconnect),
    ).resolves.toHaveLength(2);
    expect(reconnect).not.toHaveBeenCalled();
  });

  it('stops when every replay drops without anything new', async () => {
    const reconnect = vi.fn<Reconnect>(() =>
      Promise.resolve(answer([text('a')], dropped())),
    );
    const error = failure(read(answer([text('a')], dropped()), reconnect));
    await vi.runAllTimersAsync();

    await expect(error).resolves.toStrictEqual(dropped());
    expect(reconnect).toHaveBeenCalledTimes(6);
  });
});
