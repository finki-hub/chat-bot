/* eslint-disable camelcase -- wire-contract fixture fields */
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { ModelDescriptor } from '@/lib/api-types';

import {
  ComposerActions,
  type ComposerActionsProps,
} from '@/components/chat/composer-actions';
import { useUiStore } from '@/lib/ui-store';

const LUNA_ID = 'gpt-6-luna';
const LUNA_NAME = 'GPT-6 Luna';
const LUNA_OPTION_NAME = /GPT-6 Luna.*Бесплатно/u;
const GEMINI_ID = 'gemini-3.8-flash';
const GEMINI_NAME = 'Gemini 3.8 Flash';
const GEMINI_OPTION_NAME = /Gemini 3\.8 Flash.*Бесплатно/u;
const GLM_ID = 'openrouter:z-ai/glm-5.3';

const DEFAULT_MODEL = {
  id: LUNA_ID,
  name: LUNA_NAME,
  provider: 'openai',
} as const;

const MODEL_TESTID = 'composer-model';

const createProps = (
  availability: NonNullable<ModelDescriptor['availability']>,
  model: Pick<ModelDescriptor, 'id' | 'name' | 'provider'> = DEFAULT_MODEL,
): ComposerActionsProps => ({
  availableProviders: new Set(),
  groups: [
    {
      models: [
        {
          availability,
          id: model.id,
          name: model.name,
          provider: model.provider,
          sponsored_quota: {
            limit: 10,
            remaining: 8,
            resets_at: '2030-01-01T00:00:00Z',
          },
        },
      ],
      provider: model.provider,
    },
  ],
  isBusy: false,
  model: model.id,
  modelPlaceholder: 'Модел',
  modelSelectDisabled: false,
  onButtonClick: vi.fn<() => void>(),
  onModelChange: vi.fn<(model: string) => void>(),
  onReasoningChange: vi.fn<(reasoning: boolean) => void>(),
  reasoning: false,
  showModelPlaceholder: false,
  status: 'ready',
  submitDisabled: false,
});

describe('ComposerActions Luna availability', () => {
  it.each([
    ['sponsored', true, 'Бесплатно'],
    ['both', true, 'Бесплатно'],
    ['byok', false, 'Потребен е API клуч'],
    ['unavailable', false, 'Не е достапен'],
  ] as const)(
    'renders the %s state with the correct accessible label',
    async (availability, enabled, label) => {
      render(<ComposerActions {...createProps(availability)} />);
      const user = userEvent.setup();

      await user.click(screen.getByTestId(MODEL_TESTID));

      const options = await screen.findAllByRole('option');
      const option = options.find((candidate) =>
        candidate.textContent.includes(LUNA_NAME),
      );

      expect(option).not.toBeNull();

      if (option === undefined) {
        throw new Error('Luna option not found');
      }

      expect(option.getAttribute('aria-disabled')).toBe(
        enabled ? null : 'true',
      );
      expect(option).toHaveTextContent(label);

      expect(screen.queryByTestId('model-quota-note') !== null).toBe(enabled);
    },
  );

  it('shows the selected free model quota on the trigger', () => {
    render(<ComposerActions {...createProps('sponsored')} />);

    expect(screen.getByTestId('composer-model-quota')).toHaveTextContent(
      'уште 8',
    );
    expect(screen.getByTestId(MODEL_TESTID)).toHaveAccessibleDescription(
      'Уште 8 од 10 бесплатни прашања. Се обновуваат во 01:00.',
    );
  });

  it('says when a used up quota renews', () => {
    const props = createProps('sponsored');
    const groups = props.groups.map((group) => ({
      ...group,
      models: group.models.map((entry) => ({
        ...entry,

        sponsored_quota: {
          limit: 10,
          remaining: 0,

          resets_at: '2030-07-01T00:00:00Z',
        },
      })),
    }));
    render(
      <ComposerActions
        {...props}
        groups={groups}
      />,
    );

    expect(screen.getByTestId(MODEL_TESTID)).toHaveAccessibleDescription(
      'Нема повеќе бесплатни прашања за денес. Се обновуваат во 02:00.',
    );
  });

  it('keeps the both quota unchanged after selecting Luna', async () => {
    const props = { ...createProps('both'), model: 'another-model' };
    render(<ComposerActions {...props} />);
    const user = userEvent.setup();

    await user.click(screen.getByTestId(MODEL_TESTID));
    const option = await screen.findByRole('option', {
      name: LUNA_OPTION_NAME,
    });
    await user.click(option);

    expect(props.onModelChange).toHaveBeenCalledWith(LUNA_ID);
    expect(screen.queryByText('уште 8')).not.toBeInTheDocument();
  });

  it('renders a non-Luna sponsored fixture with a generic manage-credentials label', async () => {
    render(
      <ComposerActions
        {...createProps('sponsored', {
          id: GEMINI_ID,
          name: GEMINI_NAME,
          provider: 'google',
        })}
      />,
    );
    const user = userEvent.setup();

    await user.click(screen.getByTestId(MODEL_TESTID));

    const option = await screen.findByRole('option', {
      name: GEMINI_OPTION_NAME,
    });

    expect(option).toHaveTextContent('Бесплатно');
    expect(option).not.toHaveTextContent('Luna');
    expect(option).not.toHaveTextContent('OpenAI');
  });
});

describe('ComposerActions mandatory reasoning', () => {
  it('shows mandatory reasoning as enabled and prevents disabling it', async () => {
    const props = createProps('byok', {
      id: GLM_ID,
      name: 'GLM 5.3',
      provider: 'openrouter',
    });
    render(<ComposerActions {...props} />);
    const user = userEvent.setup();
    const reasoning = screen.getByTestId('composer-reasoning');

    expect(reasoning).toHaveAttribute('aria-pressed', 'true');

    expect(reasoning).toBeDisabled();

    await user.click(reasoning);

    expect(props.onReasoningChange).not.toHaveBeenCalled();
  });
});

describe('ComposerActions web search', () => {
  beforeEach(() => {
    useUiStore.setState({ webSearch: false });
  });

  it('starts off and toggles the saved setting', async () => {
    render(<ComposerActions {...createProps('both')} />);
    const user = userEvent.setup();
    const webSearch = screen.getByTestId('composer-web-search');

    expect(webSearch).toHaveAttribute('aria-pressed', 'false');
    expect(webSearch).toHaveAccessibleName(
      'Пребарување на страниците на ФИНКИ и УКИМ',
    );

    await user.click(webSearch);

    expect(useUiStore.getState().webSearch).toBe(true);
    expect(webSearch).toHaveAttribute('aria-pressed', 'true');

    await user.click(webSearch);

    expect(useUiStore.getState().webSearch).toBe(false);
  });

  it('is disabled with the rest of the composer', () => {
    render(
      <ComposerActions
        {...createProps('both')}
        disabled
      />,
    );

    expect(screen.getByTestId('composer-web-search')).toBeDisabled();
  });
});
