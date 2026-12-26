/* eslint-disable camelcase -- wire-contract fixture fields */
import type { ComponentProps } from 'react';

import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import type { ModelDescriptor } from '@/lib/api-types';

import { Composer } from '@/components/chat/composer';

const CLAUDE_ID = 'claude-sonnet-5-6';
const CLAUDE_NAME = 'Claude Sonnet 5.6';
const GPT_ID = 'gpt-5.4-mini';
const GPT_NAME = 'GPT-5.4 Mini';
const GPT_PREMIUM_ID = 'gpt-6.1-terra';
const GPT_PREMIUM_NAME = 'GPT-6.1 Terra';
const GPT_CHEAP_ID = 'gpt-6.3-astra';
const GPT_CHEAP_NAME = 'GPT-6.3 Astra';
const OLLAMA_ID = 'llama3.2:latest';
const OLLAMA_NAME = 'llama3.2:latest';
const OLLAMA_OPTION_NAME = /llama3\.2:latest/u;
const OLLAMA_UNKNOWN_ID = 'qwen3:14b';
const OLLAMA_UNKNOWN_NAME = 'qwen3:14b';
const MODEL_SELECTOR_TEST_ID = 'composer-model';
const COMPOSER_INPUT_TEST_ID = 'composer-input';
const SUBMIT_TEST_ID = 'composer-submit';
const QUEUE_TEST_ID = 'composer-queue';
const QUEUED_TEST_ID = 'question-queued';
const LUNA_ID = 'gpt-6-luna';
const LUNA_NAME = 'GPT-6 Luna';

const MODELS: ModelDescriptor[] = [
  {
    id: GPT_PREMIUM_ID,
    name: GPT_PREMIUM_NAME,
    provider: 'openai',
  },
  { id: GPT_ID, name: GPT_NAME, provider: 'openai' },
  { id: CLAUDE_ID, name: CLAUDE_NAME, provider: 'anthropic' },
  { id: OLLAMA_ID, loaded: true, name: OLLAMA_NAME, provider: 'ollama' },
  {
    id: OLLAMA_UNKNOWN_ID,
    loaded: null,
    name: OLLAMA_UNKNOWN_NAME,
    provider: 'ollama',
  },
  { id: GPT_CHEAP_ID, name: GPT_CHEAP_NAME, provider: 'openai' },
];
const ALL_PROVIDERS = new Set(['anthropic', 'ollama', 'openai']);

const setup = (overrides: Partial<ComponentProps<typeof Composer>> = {}) => {
  const onSubmit = vi
    .fn<(text: string) => Promise<boolean>>()
    .mockResolvedValue(true);
  const onStop = vi.fn<() => void>();
  const onModelChange = vi.fn<(model: string) => void>();
  const onReasoningChange = vi.fn<(reasoning: boolean) => void>();
  render(
    <Composer
      availableProviders={ALL_PROVIDERS}
      credentialsLoading={false}
      model={CLAUDE_ID}
      models={MODELS}
      onModelChange={onModelChange}
      onReasoningChange={onReasoningChange}
      onStop={onStop}
      onSubmit={onSubmit}
      reasoning={false}
      status="ready"
      {...overrides}
    />,
  );
  return { onModelChange, onReasoningChange, onStop, onSubmit };
};

const loadingComposer = (
  onSubmit: (text: string) => Promise<boolean>,
  overrides: Partial<ComponentProps<typeof Composer>> = {},
) => (
  <Composer
    availableProviders={ALL_PROVIDERS}
    credentialsLoading={false}
    model={CLAUDE_ID}
    models={[]}
    modelsLoading
    onModelChange={vi.fn<(model: string) => void>()}
    onReasoningChange={vi.fn<(reasoning: boolean) => void>()}
    onStop={vi.fn<() => void>()}
    onSubmit={onSubmit}
    reasoning={false}
    status="ready"
    {...overrides}
  />
);

const sendEarly = async () => {
  const onSubmit = vi
    .fn<(text: string) => Promise<boolean>>()
    .mockResolvedValue(true);
  const view = render(loadingComposer(onSubmit));
  const user = userEvent.setup();
  await user.type(screen.getByTestId(COMPOSER_INPUT_TEST_ID), 'Прашање{Enter}');

  expect(onSubmit).not.toHaveBeenCalled();

  return { onSubmit, user, view };
};

describe('Composer before the models load', () => {
  const loaded = { models: MODELS, modelsLoading: false };

  it('sends the question once they load', async () => {
    const { onSubmit, view } = await sendEarly();

    // The saved model is gone; the screen picks another right after loading.
    view.rerender(loadingComposer(onSubmit, { ...loaded, model: 'gone' }));

    expect(onSubmit).not.toHaveBeenCalled();

    view.rerender(loadingComposer(onSubmit, loaded));

    await waitFor(() => {
      expect(screen.getByTestId(COMPOSER_INPUT_TEST_ID)).toHaveValue('');
    });

    expect(onSubmit).toHaveBeenCalledExactlyOnceWith('Прашање', true);
  });

  it('keeps the question ready to retry when sending fails', async () => {
    const { onSubmit, user, view } = await sendEarly();
    onSubmit.mockResolvedValueOnce(false);

    view.rerender(loadingComposer(onSubmit, loaded));
    await waitFor(() => {
      expect(screen.getByTestId(SUBMIT_TEST_ID)).toBeEnabled();
    });

    expect(onSubmit).toHaveBeenCalledOnce();

    await user.click(screen.getByTestId(SUBMIT_TEST_ID));

    expect(onSubmit).toHaveBeenCalledTimes(2);
  });

  it('takes the question back when it is edited', async () => {
    const { onSubmit, user, view } = await sendEarly();

    await user.type(screen.getByTestId(COMPOSER_INPUT_TEST_ID), ' 2');
    view.rerender(loadingComposer(onSubmit, loaded));

    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByTestId(COMPOSER_INPUT_TEST_ID)).toHaveValue('Прашање 2');
  });

  it('takes the question back with the button', async () => {
    const { onSubmit, user, view } = await sendEarly();

    await user.click(screen.getByTestId(SUBMIT_TEST_ID));
    view.rerender(loadingComposer(onSubmit, loaded));

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('does not send later when the chat goes down meanwhile', async () => {
    const { onSubmit, view } = await sendEarly();

    view.rerender(loadingComposer(onSubmit, { disabled: true }));
    view.rerender(loadingComposer(onSubmit, loaded));

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('sends once when the model drops out while sending', async () => {
    const { onSubmit, view } = await sendEarly();
    onSubmit.mockReturnValue(new Promise<boolean>(() => {}));

    view.rerender(loadingComposer(onSubmit, loaded));
    view.rerender(loadingComposer(onSubmit, { ...loaded, model: 'gone' }));
    view.rerender(loadingComposer(onSubmit, loaded));

    expect(onSubmit).toHaveBeenCalledOnce();
  });

  it('gives up when no model is available', async () => {
    const { onSubmit, view } = await sendEarly();

    view.rerender(
      loadingComposer(onSubmit, { modelsError: true, modelsLoading: false }),
    );
    view.rerender(loadingComposer(onSubmit, loaded));

    expect(onSubmit).not.toHaveBeenCalled();
  });
});

const queue = async (key: string) => {
  const onSubmit = vi
    .fn<(text: string) => Promise<boolean>>()
    .mockResolvedValue(true);
  const onStop = vi.fn<() => void>();
  const at = (overrides: Partial<ComponentProps<typeof Composer>>) =>
    loadingComposer(onSubmit, {
      models: MODELS,
      modelsLoading: false,
      onStop,
      ...overrides,
    });
  const view = render(at({ status: 'streaming' }));
  const user = userEvent.setup();
  await user.type(screen.getByTestId(COMPOSER_INPUT_TEST_ID), 'А потоа?');
  await (key === 'button'
    ? user.click(screen.getByTestId(QUEUE_TEST_ID))
    : user.keyboard(key));

  expect(onSubmit).not.toHaveBeenCalled();

  return { at, onStop, onSubmit, user, view };
};

describe('Composer', () => {
  it('says when the question is too long instead of cutting it', () => {
    const { onSubmit } = setup();
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'а'.repeat(4_001) } });
    fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false });

    expect(screen.getByRole('alert')).toHaveTextContent('Прашањето е предолго');
    expect(screen.getByText('(4001/4000)')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Испрати' })).toBeDisabled();
    expect(onSubmit).not.toHaveBeenCalled();

    fireEvent.change(textarea, { target: { value: 'а'.repeat(4_000) } });

    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('submits trimmed text on Enter (no Shift)', async () => {
    const { onSubmit } = setup();
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: '  Здраво  ' } });
    fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false });

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith('Здраво', false);
    });
  });

  it('keeps the draft when submission fails before the message is accepted', async () => {
    const user = userEvent.setup();
    setup({
      onSubmit: vi
        .fn<(text: string) => Promise<boolean>>()
        .mockResolvedValue(false),
    });
    const textarea = screen.getByRole('textbox');

    await user.type(textarea, 'Не го губи прашањето');
    await user.keyboard('{Enter}');

    expect(textarea).toHaveValue('Не го губи прашањето');
  });

  it('clears the draft after submission is accepted', async () => {
    const user = userEvent.setup();
    setup();
    const textarea = screen.getByRole('textbox');

    await user.type(textarea, 'Зачувај го прашањето');
    await user.keyboard('{Enter}');

    await waitFor(() => {
      expect(textarea).toHaveValue('');
    });
  });

  it('does NOT submit on Shift+Enter (newline)', () => {
    const { onSubmit } = setup();
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'ред' } });
    fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: true });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('does NOT submit on Enter while an IME composition is active', () => {
    const { onSubmit } = setup();
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'ред' } });
    fireEvent.keyDown(textarea, { isComposing: true, key: 'Enter' });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('keeps Enter as a newline on touch keyboards', () => {
    vi.stubGlobal(
      'matchMedia',
      vi.fn((query: string) => ({
        matches: query === '(pointer: coarse) and (any-hover: none)',
      })),
    );
    try {
      const { onSubmit } = setup();
      const textarea = screen.getByRole('textbox');
      fireEvent.change(textarea, { target: { value: 'ред' } });
      fireEvent.keyDown(textarea, { key: 'Enter' });

      expect(onSubmit).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('does not submit empty/whitespace-only input', () => {
    const { onSubmit } = setup();
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: ' '.repeat(3) } });
    fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  describe('while an answer is written', () => {
    it.each(['{Enter}', 'button'])(
      'sends the next question after it (%s)',
      async (key) => {
        const { at, onSubmit, view } = await queue(key);

        expect(screen.getByTestId(QUEUED_TEST_ID)).toBeVisible();
        expect(screen.queryByTestId(QUEUE_TEST_ID)).toBeNull();

        view.rerender(at({ status: 'ready' }));
        await waitFor(() => {
          expect(screen.getByTestId(COMPOSER_INPUT_TEST_ID)).toHaveValue('');
        });

        expect(onSubmit).toHaveBeenCalledExactlyOnceWith('А потоа?', true);
      },
    );

    it('keeps the question in the box when the answer fails', async () => {
      const { at, onSubmit, view } = await queue('{Enter}');

      view.rerender(at({ answerFailed: true, status: 'streaming' }));
      view.rerender(at({ answerFailed: true, status: 'ready' }));

      expect(onSubmit).not.toHaveBeenCalled();
      expect(screen.getByTestId(COMPOSER_INPUT_TEST_ID)).toHaveValue(
        'А потоа?',
      );
    });

    it('keeps the question in the box when the answer is stopped', async () => {
      const { at, onStop, onSubmit, user, view } = await queue('{Enter}');

      await user.click(screen.getByTestId(SUBMIT_TEST_ID));
      view.rerender(at({ status: 'ready' }));

      expect(onStop).toHaveBeenCalledOnce();
      expect(onSubmit).not.toHaveBeenCalled();
    });

    it('waits while a dropped answer is loaded', async () => {
      const { at, onSubmit, view } = await queue('{Enter}');

      view.rerender(at({ status: 'error' }));

      expect(onSubmit).not.toHaveBeenCalled();

      view.rerender(at({ status: 'ready' }));
      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalledOnce();
      });
    });

    it('does not offer to queue after a failed answer', () => {
      setup({ answerFailed: true, status: 'streaming' });
      fireEvent.change(screen.getByTestId(COMPOSER_INPUT_TEST_ID), {
        target: { value: 'А потоа?' },
      });

      expect(screen.queryByTestId(QUEUE_TEST_ID)).toBeNull();
    });

    it('can be told not to send it', async () => {
      const { at, onSubmit, user, view } = await queue('{Enter}');

      await user.click(
        screen.getByRole('button', { name: 'Откажи го испраќањето' }),
      );
      view.rerender(at({ status: 'ready' }));

      expect(onSubmit).not.toHaveBeenCalled();
    });
  });

  it('sends once when clicked twice in the same frame', async () => {
    const { onSubmit } = setup();
    fireEvent.change(screen.getByTestId(COMPOSER_INPUT_TEST_ID), {
      target: { value: 'Прашање' },
    });

    const button = screen.getByTestId(SUBMIT_TEST_ID);
    act(() => {
      button.click();
      button.click();
    });

    await waitFor(() => {
      expect(screen.getByTestId(COMPOSER_INPUT_TEST_ID)).toHaveValue('');
    });

    expect(onSubmit).toHaveBeenCalledOnce();
  });

  it('does not stop the answer on the second click of a double-click', () => {
    const now = vi.spyOn(performance, 'now').mockReturnValue(1_000);
    const onStop = vi.fn<() => void>();
    const onSubmit = vi
      .fn<(text: string) => Promise<boolean>>()
      .mockResolvedValue(true);
    const view = render(
      loadingComposer(onSubmit, {
        models: MODELS,
        modelsLoading: false,
        onStop,
      }),
    );
    fireEvent.change(screen.getByTestId(COMPOSER_INPUT_TEST_ID), {
      target: { value: 'Прашање' },
    });
    fireEvent.click(screen.getByTestId(SUBMIT_TEST_ID));
    view.rerender(
      loadingComposer(onSubmit, {
        models: MODELS,
        modelsLoading: false,
        onStop,
        status: 'submitted',
      }),
    );

    now.mockReturnValue(1_200);
    fireEvent.click(screen.getByTestId(SUBMIT_TEST_ID));

    expect(onStop).not.toHaveBeenCalled();

    now.mockReturnValue(1_600);
    fireEvent.click(screen.getByTestId(SUBMIT_TEST_ID));

    expect(onStop).toHaveBeenCalledOnce();

    now.mockRestore();
  });

  it('calls onStop when the submit button is clicked while streaming', () => {
    const { onStop } = setup({ status: 'streaming' });
    fireEvent.click(screen.getByTestId(SUBMIT_TEST_ID));

    expect(onStop).toHaveBeenCalledOnce();
  });

  it('keeps the Stop button clickable while streaming even when disabled', () => {
    const { onStop } = setup({ disabled: true, status: 'streaming' });
    const button = screen.getByTestId(SUBMIT_TEST_ID);

    expect(button).toBeEnabled();

    fireEvent.click(button);

    expect(onStop).toHaveBeenCalledOnce();
  });

  it('disables the input and submit button when disabled and idle', () => {
    setup({ disabled: true, status: 'ready' });

    expect(screen.getByTestId(COMPOSER_INPUT_TEST_ID)).toBeDisabled();
    expect(screen.getByTestId(SUBMIT_TEST_ID)).toBeDisabled();
  });

  it('renders every model as an option, labelled by its display name', async () => {
    setup();
    const user = userEvent.setup();
    await user.click(screen.getByTestId(MODEL_SELECTOR_TEST_ID));

    await expect(
      screen.findByRole('option', { name: CLAUDE_NAME }),
    ).resolves.toBeInTheDocument();
    expect(screen.getByRole('option', { name: GPT_NAME })).toBeInTheDocument();
    expect(
      screen.getByRole('option', { name: GPT_PREMIUM_NAME }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('option', { name: OLLAMA_OPTION_NAME }),
    ).toHaveTextContent('Вчитан');
    expect(
      screen.getByRole('option', { name: OLLAMA_UNKNOWN_NAME }),
    ).not.toHaveTextContent('Не е вчитан');
  });

  it('groups models only by provider in catalog order', async () => {
    setup();
    const user = userEvent.setup();
    await user.click(screen.getByTestId(MODEL_SELECTOR_TEST_ID));

    const providerLabels = await screen.findAllByTestId('model-provider-label');

    expect(providerLabels.map((label) => label.textContent)).toStrictEqual([
      'OpenAI',
      'Anthropic',
      'Ollama',
    ]);
  });

  it('focuses the input when typing starts elsewhere on the page', () => {
    setup({ status: 'error' });
    const textarea = screen.getByTestId(COMPOSER_INPUT_TEST_ID);

    expect(textarea).not.toHaveFocus();

    fireEvent.keyDown(document.body, { key: 'к' });

    expect(textarea).toHaveFocus();
  });

  it('ignores shortcuts and non-character keys for type-to-focus', () => {
    setup({ status: 'error' });
    const textarea = screen.getByTestId(COMPOSER_INPUT_TEST_ID);

    fireEvent.keyDown(document.body, { ctrlKey: true, key: 'a' });
    fireEvent.keyDown(document.body, { key: 'ArrowDown' });

    expect(textarea).not.toHaveFocus();
  });

  it('does not steal typing from a programmatically focused option', () => {
    setup({ status: 'error' });
    render(
      <button
        tabIndex={-1}
        type="button"
      >
        Контрола
      </button>,
    );
    const textarea = screen.getByTestId(COMPOSER_INPUT_TEST_ID);
    const control = screen.getByRole('button', { name: 'Контрола' });

    control.setAttribute('role', 'option');
    control.focus();
    fireEvent.keyDown(control, { key: 'к' });

    expect(control).toHaveFocus();
    expect(textarea).not.toHaveFocus();
  });

  it('focuses the input when typing after using an ordinary button', () => {
    setup({ status: 'error' });
    render(<button type="button">Контрола</button>);
    const textarea = screen.getByTestId(COMPOSER_INPUT_TEST_ID);
    const control = screen.getByRole('button', { name: 'Контрола' });

    control.focus();
    fireEvent.keyDown(control, { key: 'к' });

    expect(textarea).toHaveFocus();
  });

  it('reports model changes', async () => {
    const { onModelChange } = setup();
    const user = userEvent.setup();
    await user.click(screen.getByTestId(MODEL_SELECTOR_TEST_ID));
    await user.click(await screen.findByRole('option', { name: GPT_NAME }));

    expect(onModelChange).toHaveBeenCalledWith(GPT_ID);
  });

  it('shows models without provider credentials as disabled', async () => {
    const { onModelChange } = setup({
      availableProviders: new Set(['anthropic']),
    });
    const user = userEvent.setup();

    await user.click(screen.getByTestId(MODEL_SELECTOR_TEST_ID));

    const unavailableLabel = await screen.findByText(GPT_NAME);
    const unavailable = unavailableLabel.closest('[role="option"]');

    expect(unavailable).not.toBeNull();

    if (unavailable === null) {
      throw new Error('Unavailable model option not found');
    }

    expect(unavailable).toHaveAttribute('aria-disabled', 'true');
    expect(unavailable).toHaveTextContent('Потребен е API клуч');

    await user.click(unavailable);

    expect(onModelChange).not.toHaveBeenCalled();
  });

  it('keeps configured provider models selectable', async () => {
    const { onModelChange } = setup({
      availableProviders: new Set(['openai']),
      model: GPT_PREMIUM_ID,
    });
    const user = userEvent.setup();

    await user.click(screen.getByTestId(MODEL_SELECTOR_TEST_ID));
    await user.click(await screen.findByRole('option', { name: GPT_NAME }));

    expect(onModelChange).toHaveBeenCalledWith(GPT_ID);
  });

  it('blocks submission when the selected model provider is unavailable', () => {
    const { onSubmit } = setup({ availableProviders: new Set(['openai']) });
    const textarea = screen.getByRole('textbox');

    fireEvent.change(textarea, { target: { value: 'Прашање' } });
    fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false });

    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByTestId(SUBMIT_TEST_ID)).toBeDisabled();
  });

  it('submits with a sponsored model without its provider credential', async () => {
    const { onSubmit } = setup({
      availableProviders: new Set(),
      model: LUNA_ID,
      models: [
        {
          availability: 'sponsored',
          id: LUNA_ID,
          name: LUNA_NAME,
          provider: 'openai',
          sponsored_quota: {
            limit: 10,
            remaining: 8,
            resets_at: '2030-01-01T00:00:00Z',
          },
        },
      ],
    });
    const textarea = screen.getByRole('textbox');

    fireEvent.change(textarea, { target: { value: 'Прашање за Луна' } });
    fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false });

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith('Прашање за Луна', false);
    });
  });

  it('surfaces credential loading errors and disables model selection', () => {
    setup({ credentialsError: true });

    expect(screen.getByTestId(MODEL_SELECTOR_TEST_ID)).toBeDisabled();
    expect(screen.getByTestId(MODEL_SELECTOR_TEST_ID)).toHaveTextContent(
      'API клучевите се недостапни',
    );
  });

  it('toggles reasoning for a reasoning-capable model', () => {
    const { onReasoningChange } = setup({ model: CLAUDE_ID, reasoning: false });
    const pill = screen.getByTestId('composer-reasoning');

    expect(pill).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(pill);

    expect(onReasoningChange).toHaveBeenCalledWith(true);
  });

  it('disables the reasoning toggle for non-capable models', () => {
    setup({ model: 'qwen3:30b-a3b-instruct-2507-q4_K_M', reasoning: false });

    expect(screen.getByTestId('composer-reasoning')).toBeDisabled();
  });
});
