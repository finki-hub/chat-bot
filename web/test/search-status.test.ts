import { FileText, Globe, Megaphone, Search, Wrench } from 'lucide-react';
import { describe, expect, it } from 'vitest';

import { translators } from '@/lib/i18n';
import {
  isSearchTool,
  toolCallIcon,
  toolCallLabel,
  toolCallShortLabel,
} from '@/lib/search-status';

const t = translators.mk;

describe('toolCallIcon', () => {
  it('keeps search icons and marks announcements and data tools apart', () => {
    expect(toolCallIcon('search_knowledge_base')).toBe(Search);
    expect(toolCallIcon('search_documents')).toBe(FileText);
    expect(toolCallIcon('search_announcements')).toBe(Megaphone);
    expect(toolCallIcon('get_announcement')).toBe(Megaphone);
    expect(toolCallIcon('list_courses')).toBe(Wrench);
  });

  it('shows the web search as a search with its own icon and label', () => {
    expect(toolCallIcon('search_web')).toBe(Globe);
    expect(isSearchTool('search_web')).toBe(true);
    expect(toolCallLabel(t, 'search_web')).toBe(
      'Пребарување на страниците на ФИНКИ и УКИМ',
    );
    expect(toolCallShortLabel(t, 'search_web')).toBe('Веб');
  });

  it('does not count announcement tools as knowledge-base searches', () => {
    expect(isSearchTool('search_announcements')).toBe(false);
  });
});

describe('toolCallLabel', () => {
  it.each([
    ['query_data', 'Пребарување низ податоците на ФИНКИ'],
    ['find_publications', 'Пребарување на научните трудови'],
    ['find_theses', 'Проверка на дипломските и магистерските работи'],
    ['stats', 'Проверка на бројките'],
    ['schedule', 'Проверка на распоредот на часови'],
    ['get_leadership', 'Проверка на управата и телата на факултетот'],
    ['list_partners', 'Проверка на партнерските компании'],
    ['list_internships', 'Пребарување на огласите за пракса'],
    ['list_payments', 'Проверка на уплатите'],
    ['list_service_status', 'Проверка дали работат сервисите'],
    ['list_consultations', 'Проверка на консултациите'],
  ])('gives %s its own label', (tool, label) => {
    expect(toolCallLabel(t, tool)).toBe(label);
  });
});
