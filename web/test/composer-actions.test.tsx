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
const LUNA_NAME_PATTERN = /Luna/u;
const GEMINI_ID = 'gemini-helium';
const GEMINI_NAME = 'Gemini Helium';
const GEMINI_OPTION_NAME = /Gemini Helium.*Бесплатно/u;
const GLM_ID = 'openrouter:z-ai/glm-5.4';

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
    // A second usable model, since the menu is left out for one.
    {
      models: [
        {
          availability: 'sponsored',
          id: 'other-model',
          name: 'Друг модел',
          provider: 'ollama',
        },
      ],
      provider: 'ollama',
    },
  ],
  isBusy: false,
  model: model.id,
  modelPlaceholder: 'Модел',
  modelSelectDisabled: false,
  onButtonClick: vi.fn<() => void>(),
  onModelChange: vi.fn<(model: string) => void>(),
  onQueue: undefined,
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

      expect(screen.getByTestId('model-quota-note')).toHaveTextContent(
        enabled ? '8 од 10' : 'Нема повеќе',
      );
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

  // The API marks the free model so once the user's, or everyone's, are used.
  it.each([0, 3])(
    'explains a used up quota when %i of the own questions are left',
    async (remaining) => {
      const props = createProps('unavailable');
      const groups = props.groups.map((group) => ({
        ...group,
        models: group.models.map((entry) => ({
          ...entry,

          sponsored_quota: {
            limit: 10,
            remaining,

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
      const usedUp =
        'Нема повеќе бесплатни прашања за денес. Се обновуваат во 02:00.';

      expect(screen.getByTestId('quota-used-up')).toHaveTextContent(usedUp);

      await userEvent.setup().click(screen.getByTestId(MODEL_TESTID));

      expect(screen.getByTestId('model-quota-note')).toHaveTextContent(usedUp);
      expect(
        screen.getByRole('option', { name: LUNA_NAME_PATTERN }),
      ).toHaveAccessibleDescription(usedUp);
    },
  );

  it('leaves the quota off the trigger when the own key answers', () => {
    render(<ComposerActions {...createProps('byok')} />);

    expect(screen.queryByTestId('composer-model-quota')).toBeNull();
    expect(screen.queryByTestId('quota-used-up')).toBeNull();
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

const oneUsableModel = (): ComposerActionsProps => {
  const props = createProps('sponsored');
  const locked = {
    availability: 'byok',
    id: GEMINI_ID,
    name: GEMINI_NAME,
    provider: 'google',
  } as const;

  return {
    ...props,
    groups: [
      ...props.groups.slice(0, 1),
      { models: [locked], provider: 'google' },
    ],
  };
};

describe('ComposerActions with one usable model', () => {
  it('shows only the questions left, without a menu', () => {
    render(<ComposerActions {...oneUsableModel()} />);

    expect(screen.queryByTestId(MODEL_TESTID)).not.toBeInTheDocument();
    expect(screen.getByTestId('composer-single-model')).toHaveTextContent(
      'Уште 8 од 10 бесплатни прашања. Се обновуваат во 01:00.',
    );
    expect(screen.getByText('Размислување')).not.toHaveClass('hidden');
    expect(screen.getByText('Веб')).not.toHaveClass('hidden');
  });

  it('tells the limit and the renewal time on a tap', async () => {
    render(<ComposerActions {...oneUsableModel()} />);

    expect(screen.queryByTestId('quota-popover')).not.toBeInTheDocument();

    await userEvent.setup().click(screen.getByTestId('composer-single-model'));

    expect(screen.getByTestId('quota-popover')).toHaveTextContent(
      'Уште 8 од 10 бесплатни прашања. Се обновуваат во 01:00.',
    );
  });

  it('lists the models of a saved key and no others', async () => {
    const props = oneUsableModel();
    render(
      <ComposerActions
        {...props}
        availableProviders={new Set(['google'])}
        groups={[
          ...props.groups,
          {
            models: [
              {
                availability: 'byok',
                id: GLM_ID,
                name: 'GLM 5.4',
                provider: 'openrouter',
              },
            ],
            provider: 'openrouter',
          },
        ]}
      />,
    );

    await userEvent.setup().click(screen.getByTestId(MODEL_TESTID));

    expect(
      screen.getAllByRole('option').map((option) => option.textContent),
    ).toStrictEqual(['GPT-6 LunaБесплатно', GEMINI_NAME]);
  });
});

describe('ComposerActions mandatory reasoning', () => {
  it('shows mandatory reasoning as enabled and prevents disabling it', async () => {
    const props = createProps('byok', {
      id: GLM_ID,
      name: 'GLM 5.4',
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

  it('keeps the used-up free model next to an own-key one', async () => {
    const props = createProps('unavailable');
    render(
      <ComposerActions
        {...props}
        availableProviders={new Set(['google'])}
        model={GEMINI_ID}
      />,
    );

    await userEvent.setup().click(screen.getByTestId(MODEL_TESTID));

    expect(
      screen.getByRole('option', { name: LUNA_NAME_PATTERN }),
    ).toHaveAttribute('aria-disabled', 'true');
  });

  it('keeps the menu when the only model cannot be used', () => {
    const props = oneUsableModel();
    render(
      <ComposerActions
        {...props}
        groups={props.groups.slice(1)}
      />,
    );

    expect(screen.getByTestId(MODEL_TESTID)).toBeInTheDocument();
  });
});
