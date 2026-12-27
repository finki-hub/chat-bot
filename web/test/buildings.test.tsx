import { render, screen, within } from '@testing-library/react';
import { readdirSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import {
  BUILDINGS,
  embedMapUrl,
  googleMapsUrl,
  mapPictureUrl,
  selectBuildings,
} from '@/lib/buildings';

const OPEN_IN_GOOGLE_MAPS = /Отвори во Google Maps/u;

const codes = (...args: Parameters<typeof selectBuildings>) =>
  selectBuildings(...args).map((building) => building.code);

describe('selectBuildings', () => {
  it('shows the building a question names', () => {
    expect(codes([], 'ПФ значи Педагошки факултет.', 'Што е ПФ')).toStrictEqual(
      ['ПФ'],
    );
  });

  it('understands Latin names', () => {
    expect(codes([], 'Бараките се до ФЕИТ.', 'kade se barakite?')).toContain(
      'Бараки',
    );
    expect(codes([], '', 'kade e pf')).toStrictEqual(['ПФ']);
  });

  it('understands names with the definite article', () => {
    expect(codes([], '', 'Каде е Машинскиот факултет?')).toStrictEqual(['МФ']);
    expect(codes([], '', 'kade e pedagoskiot')).toStrictEqual(['ПФ']);
  });

  it('shows buildings the answer names only for location questions', () => {
    const answer = 'Студентската служба е во ТМФ, до кабинетот 117.';

    expect(codes([], answer, 'Каде е Студентската служба?')).toStrictEqual([
      'ТМФ',
    ]);
    expect(codes([], answer, 'Кога работи Студентската служба?')).toStrictEqual(
      [],
    );
  });

  it('shows the main building only for its rooms or a question asking where it is', () => {
    expect(
      codes([], 'ФИНКИ нуди пракса.', 'Нуди ли ФИНКИ пракса?'),
    ).toStrictEqual([]);
    expect(codes([], 'На ФИНКИ.', 'Каде е ФИНКИ?')).toStrictEqual(['ФИНКИ']);
    expect(
      codes([{ building: 'ФИНКИ', name: '138' }], 'Во 138.'),
    ).toStrictEqual(['ФИНКИ']);
  });

  it('does not mistake an annex for its parent building', () => {
    expect(codes([], 'Тоа е во Анекс на ФЕИТ.', 'Каде е 315?')).toStrictEqual([
      'Анекс на ФЕИТ',
    ]);
  });

  it('puts room buildings first and shows at most two', () => {
    expect(
      codes(
        [{ building: 'ПФ', name: '114' }],
        'Во ТМФ, ФЕИТ и Бараките.',
        'Каде е 114?',
      ),
    ).toStrictEqual(['ПФ', 'ТМФ']);
  });
});

describe('selectBuildings ignores buildings named in passing', () => {
  it('needs a location or "what is" question', () => {
    expect(
      codes(
        [],
        'Од ФЕИТ предаваат двајца.',
        'Кои професори од ФЕИТ предаваат ВИ?',
      ),
    ).toStrictEqual([]);
  });

  it('does not read "каде" inside other words', () => {
    expect(
      codes(
        [],
        'Семестарот почнува во ТМФ.',
        'Кога почнува академската година?',
      ),
    ).toStrictEqual([]);
  });

  it('knows the inflected annex names', () => {
    expect(
      codes([], 'Кабинетот е во Анексот на ФЕИТ.', 'Каде е кабинетот?'),
    ).toStrictEqual(['Анекс на ФЕИТ']);
  });
});

describe('building links', () => {
  it('has a saved map picture of every building', () => {
    expect(
      readdirSync('public/maps').map((name) => `/maps/${name}`),
    ).toStrictEqual(
      expect.arrayContaining(
        BUILDINGS.map((building) => mapPictureUrl(building)),
      ),
    );
  });

  const [pf] = selectBuildings([], '', 'Што е ПФ');

  it('opens the place in Google Maps', () => {
    expect(pf && googleMapsUrl(pf)).toBe(
      'https://maps.google.com/?cid=17916382581966404991',
    );
  });

  it('embeds an OpenStreetMap view with the pin', () => {
    expect(pf && embedMapUrl(pf)).toContain('marker=42.000141,21.405417');
  });
});

describe('ChatWidgets building map', () => {
  it('renders a map card for a building the question names', () => {
    render(
      <ChatWidgets
        answer="ПФ значи Педагошки факултет."
        question="Што е ПФ"
        widgets={[]}
      />,
    );

    const card = screen.getByTestId('widget-buildings');

    expect(card).toHaveTextContent('Педагошки факултет (ПФ)');
    expect(
      within(card).getByTitle('Мапа: Педагошки факултет (ПФ)'),
    ).toHaveAttribute('src', expect.stringContaining('openstreetmap.org'));
    expect(
      within(card)
        .getByRole('link', { name: OPEN_IN_GOOGLE_MAPS })
        .getAttribute('href'),
    ).toBe('https://maps.google.com/?cid=17916382581966404991');
  });

  it('renders nothing for an answer with no building', () => {
    render(
      <ChatWidgets
        answer="Рокот е 20 декември."
        question="Кој е рокот?"
        widgets={[]}
      />,
    );

    expect(screen.queryByTestId('widget-buildings')).toBeNull();
  });
});
