import type { TKey } from '@/lib/i18n';
import type { Room } from '@/lib/widgets';

import { wordIndex, wordPattern } from '@/lib/word-match';

export type Building = {
  // The location code the room data uses.
  code: string;
  // Google's id for the place, so the link opens the named place, not a bare pin.
  googleCid: string;
  lat: number;
  lon: number;
  nameKey: TKey;
};

type BuildingEntry = Building & {
  // Words that name the building in a question or answer, Latin included.
  aliases: readonly string[];
  // Named in nearly every answer: shown only for its rooms or a question asking where it is.
  common?: boolean;
};

export const BUILDINGS: readonly BuildingEntry[] = [
  {
    aliases: [
      'Анекс на ФЕИТ',
      'Анексот на ФЕИТ',
      'INNOFEIT',
      'aneks na feit',
      'aneksot na feit',
      'FEIT annex',
      'FEEIT annex',
      'aneksi i FEIT',
      'FEIT ek binası',
    ],
    code: 'Анекс на ФЕИТ',
    googleCid: '7779452258757833087',
    lat: 42.0043468,
    lon: 21.4082809,
    nameKey: 'building.annexFeit',
  },
  {
    aliases: [
      'Анекс на МФ',
      'Анексот на МФ',
      'aneks na mf',
      'aneksot na mf',
      'Mechanical Engineering annex',
      'MF annex',
      'aneksi i MF',
      'MF ek binası',
      'Makine Fakültesi ek binası',
    ],
    code: 'Анекс на МФ',
    googleCid: '14238564012626842377',
    lat: 42.0041537,
    lon: 21.4088802,
    nameKey: 'building.annexMf',
  },
  {
    aliases: [
      'Бараки',
      'Барака',
      'Бараките',
      'baraki',
      'baraka',
      'barracks',
      'barakat',
      'barakalar',
    ],
    code: 'Бараки',
    googleCid: '15245054302554872475',
    lat: 42.004775,
    lon: 21.4065968,
    nameKey: 'building.barracks',
  },
  {
    aliases: [
      'МФ',
      'Машински факултет',
      'Машински',
      'Машинскиот',
      'mf',
      'masinski',
      'masinskiot',
      'mashinski',
      'Mechanical Engineering',
      'Makinerisë',
      'Makineri',
      'Makine Fakültesi',
    ],
    code: 'МФ',
    googleCid: '1169850249242927949',
    lat: 42.0048243,
    lon: 21.4082916,
    nameKey: 'building.mf',
  },
  {
    aliases: [
      'ПФ',
      'Педагошки факултет',
      'Педагошки',
      'Педагошкиот',
      'pf',
      'pedagoski',
      'pedagoskiot',
      'pedagoshki',
      'Faculty of Pedagogy',
      'Pedagogjik',
      'Pedagoji Fakültesi',
    ],
    code: 'ПФ',
    googleCid: '17916382581966404991',
    lat: 42.0001412,
    lon: 21.4054175,
    nameKey: 'building.pf',
  },
  {
    aliases: [
      'ТМФ',
      'Технолошко-металуршки',
      'Технолошко-металуршкиот',
      'tmf',
      'Technology and Metallurgy',
      'Teknologjik-Metalurgjik',
      'Teknoloji ve Metalurji',
    ],
    code: 'ТМФ',
    googleCid: '11203061637219731591',
    lat: 42.0048366,
    lon: 21.4097959,
    nameKey: 'building.tmf',
  },
  {
    aliases: [
      'ФЕИТ',
      'Факултет за електротехника',
      'feit',
      'FEEIT',
      'Faculty of Electrical Engineering',
      'Fakulteti i Elektroteknikës',
      'Elektroteknik Fakültesi',
    ],
    code: 'ФЕИТ',
    googleCid: '9328861669193526998',
    lat: 42.0049819,
    lon: 21.4083132,
    nameKey: 'building.feit',
  },
  {
    aliases: ['ФИНКИ', 'finki'],
    code: 'ФИНКИ',
    common: true,
    googleCid: '3735003924956476004',
    lat: 42.0041182,
    lon: 21.4095479,
    nameKey: 'building.finki',
  },
];

const MAX_BUILDINGS = 2;

// Asking where something is, in Cyrillic or Latin; stems start a word, so "академска" is not "каде".
const WHERE_QUESTION = wordPattern([
  'каде',
  'kade',
  'локациј',
  'lokacij',
  'мапа',
  'mapa',
  'стигн',
  'stign',
  'наоѓа',
  'naogja',
  'адреса',
  'adresa',
  'зграда',
  'zgrada',
  // English
  '(?:the|what|whose) address',
  'building',
  'how (?:can|do) (?:i|we) get to',
  'how to get to',
  'locat',
  String.raw`map(?!\p{Letter})`,
  'where',
  // Albanian
  'gjend[ei]',
  'hart[aë]',
  String.raw`ku(?!\p{Letter})`,
  'ndërtes',
  'ndodhe[nt]',
  'vendndodh',
  // Turkish
  'adres',
  String.raw`bina(?:da|s[ıi])?(?!\p{Letter})`,
  'harita',
  'konum',
  'nas[ıi]l gid',
  'nered',
]);

// Asking what a name means, as in "Што е ПФ".
const WHAT_IS_QUESTION = wordPattern(
  [
    'што е',
    'shto e',
    'sto e',
    'što e',
    // English
    'what is',
    "what['’]s",
    // Albanian
    "ç['’]është",
    'cfare eshte',
    'çfarë është',
    // Turkish
    'ne demek',
    'nedir',
  ],
  true,
);

const isAnnex = (building: BuildingEntry): boolean =>
  building.code.startsWith('Анекс');

const ANNEX_ALIASES = BUILDINGS.filter(isAnnex).flatMap((building) =>
  building.aliases.map((alias) => alias.toLocaleLowerCase('mk')),
);

// Annex names contain their parent's code, so they are blanked before the parents are matched.
const withoutAnnexes = (text: string): string => {
  let rest = text.toLocaleLowerCase('mk');

  for (const alias of ANNEX_ALIASES) {
    rest = rest.replaceAll(alias, ' '.repeat(alias.length));
  }

  return rest;
};

// Where the text first names the building, or -1.
const mentioned = (text: string, building: BuildingEntry): number => {
  const searched = isAnnex(building) ? text : withoutAnnexes(text);
  const indexes = building.aliases
    .map((alias) => wordIndex(searched, alias))
    .filter((index) => index !== -1);

  return indexes.length > 0 ? Math.min(...indexes) : -1;
};

type Texts = {
  answer: string;
  asksWhat: boolean;
  asksWhere: boolean;
  question: string;
};

// The question's mentions sort before those only the answer makes; -1 when neither counts.
const mentionOrder = (
  building: BuildingEntry,
  { answer, asksWhat, asksWhere, question }: Texts,
): number => {
  const common = building.common === true;
  // A building named in passing ("професори од ФЕИТ") is not a reason for a map.
  const asksAbout = asksWhere || (asksWhat && !common);
  const inQuestion = asksAbout ? mentioned(question, building) : -1;

  if (inQuestion !== -1) {
    return inQuestion;
  }

  const inAnswer = !asksWhere || common ? -1 : mentioned(answer, building);

  return inAnswer === -1 ? -1 : question.length + inAnswer;
};

const toBuilding = ({ code, googleCid, lat, lon, nameKey }: BuildingEntry) => ({
  code,
  googleCid,
  lat,
  lon,
  nameKey,
});

// The buildings to show a map for: those of the room cards, and those a location
// or "what is" question or its answer names.
export const selectBuildings = (
  rooms: readonly Room[],
  answer: string,
  question = '',
): Building[] => {
  const asksWhat = WHAT_IS_QUESTION.test(question);
  const asksWhere = WHERE_QUESTION.test(question);
  const found = new Map<string, { index: number; item: Building }>();

  for (const [index, room] of rooms.entries()) {
    const building = BUILDINGS.find((entry) => entry.code === room.building);

    if (building !== undefined && !found.has(building.code)) {
      found.set(building.code, { index, item: toBuilding(building) });
    }
  }

  for (const building of BUILDINGS) {
    const index = found.has(building.code)
      ? -1
      : mentionOrder(building, { answer, asksWhat, asksWhere, question });

    if (index !== -1) {
      found.set(building.code, {
        index: rooms.length + index,
        item: toBuilding(building),
      });
    }
  }

  return found
    .values()
    .toArray()
    .toSorted((a, b) => a.index - b.index)
    .slice(0, MAX_BUILDINGS)
    .map(({ item }) => item);
};

export const buildingByCode = (code: string): Building | undefined => {
  const entry = BUILDINGS.find((building) => building.code === code);

  return entry === undefined ? undefined : toBuilding(entry);
};

export const googleMapsUrl = (building: Building): string =>
  `https://maps.google.com/?cid=${building.googleCid}`;

// A saved OpenStreetMap picture with the building in the middle: 960x240 pixels
// of its zoom 18 tiles. A new or moved building needs a new one.
export const mapPictureUrl = (building: Building): string =>
  `/maps/${building.googleCid}.webp`;

// OpenStreetMap's embeddable map around the building, with its pin.
export const embedMapUrl = (building: Building, compact = false): string => {
  const lonSpan = 0.0025;
  // A lower map needs a lower area, or it zooms out to fit.
  const latSpan = compact ? 0.0007 : 0.0012;
  const bbox = [
    building.lon - lonSpan,
    building.lat - latSpan,
    building.lon + lonSpan,
    building.lat + latSpan,
  ]
    .map((value) => value.toFixed(6))
    .join(',');

  return `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${building.lat.toFixed(6)},${building.lon.toFixed(6)}`;
};
