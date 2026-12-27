import {
  FileText,
  Globe,
  type LucideIcon,
  Megaphone,
  MessageCircleQuestion,
  Search,
  Wrench,
} from 'lucide-react';

import { type TKey, type Translate } from '@/lib/i18n';

export const SEARCH_STAGES = [
  'contextualize',
  'retrieve',
  'rerank',
  'context',
  'generate',
] as const;

export type SearchStage = (typeof SEARCH_STAGES)[number];

/* eslint-disable camelcase -- keys are backend tool names, not camelCase identifiers */
const TOOL_ICONS: Record<string, LucideIcon> = {
  faq_search: MessageCircleQuestion,
  search_docs: FileText,
  search_documents: FileText,
  search_knowledge_base: Search,
  search_web: Globe,
};

const TOOL_LABELS: Record<string, TKey> = {
  faq_search: 'searchTool.faq_search',
  search_docs: 'searchTool.search_docs',
  search_documents: 'searchTool.search_documents',
  search_knowledge_base: 'searchTool.search_knowledge_base',
  search_web: 'searchTool.search_web',
};
/* eslint-enable camelcase -- keys are backend tool names, not camelCase identifiers */

export const isSearchStage = (value: string): value is SearchStage =>
  (SEARCH_STAGES as readonly string[]).includes(value);

const STAGE_LABELS: Record<SearchStage, TKey> = {
  context: 'searchStage.context',
  contextualize: 'searchStage.contextualize',
  generate: 'searchStage.generate',
  rerank: 'searchStage.rerank',
  retrieve: 'searchStage.retrieve',
};

export const searchStageLabel = (t: Translate, stage: SearchStage): string =>
  t(STAGE_LABELS[stage]);

export const searchToolIcon = (tool: string | undefined): LucideIcon =>
  tool === undefined ? Search : (TOOL_ICONS[tool] ?? Search);

// Tool-call rows: search tools keep their icon; data tools (courses, staff,
// timetables, ...) get a wrench so they do not read as searches.
export const toolCallIcon = (tool: string): LucideIcon =>
  TOOL_ICONS[tool] ?? (tool.includes('announcement') ? Megaphone : Wrench);

export const isSearchTool = (tool: string): boolean =>
  Object.hasOwn(TOOL_ICONS, tool);

export const searchToolLabel = (
  t: Translate,
  tool: string | undefined,
): string =>
  t(
    (tool === undefined ? undefined : TOOL_LABELS[tool]) ??
      'searchTool.fallback',
  );

// Matched by name fragment in order (mirrors the API's table), so specific
// fragments come before general ones.
const DATA_TOOL_LABELS: ReadonlyArray<readonly [string, TKey]> = [
  ['query_data', 'toolLabel.data'],
  ['recommend_diploma_committee', 'toolLabel.committee'],
  ['exam_session', 'toolLabel.examSessions'],
  ['list_exams', 'toolLabel.exams'],
  ['timetable', 'toolLabel.timetable'],
  ['schedule', 'toolLabel.timetable'],
  ['consultation', 'toolLabel.consultations'],
  ['weekly_topics', 'toolLabel.weeklyTopics'],
  ['study_program', 'toolLabel.studyPrograms'],
  ['academic_calendar', 'toolLabel.academicCalendar'],
  ['course', 'toolLabel.courses'],
  ['staff', 'toolLabel.staff'],
  ['leadership', 'toolLabel.leadership'],
  ['publication', 'toolLabel.publications'],
  ['theses', 'toolLabel.theses'],
  ['stats', 'toolLabel.stats'],
  ['room', 'toolLabel.rooms'],
  ['diploma', 'toolLabel.diplomas'],
  ['master', 'toolLabel.masters'],
  ['compan', 'toolLabel.companies'],
  ['partner', 'toolLabel.partners'],
  ['internship', 'toolLabel.internships'],
  ['payment', 'toolLabel.payments'],
  ['service_status', 'toolLabel.serviceStatus'],
  ['quote', 'toolLabel.quote'],
];

// Tool rows outlive the call, so labels are tense-neutral noun phrases and the
// status icon carries running/done. The API's first-person `title` is meant for
// live status messages (Discord), so it is not shown here.
/* eslint-disable camelcase -- keys are backend tool names, not camelCase identifiers */
const SHORT_TOOL_LABELS: Record<string, TKey> = {
  faq_search: 'searchToolShort.faq_search',
  search_docs: 'searchToolShort.search_docs',
  search_documents: 'searchToolShort.search_documents',
  search_knowledge_base: 'searchToolShort.search_knowledge_base',
  search_web: 'searchToolShort.search_web',
};
/* eslint-enable camelcase -- keys are backend tool names, not camelCase identifiers */

// A compact name for narrow screens, so the query stays readable; null keeps
// the full label.
export const toolCallShortLabel = (
  t: Translate,
  tool: string,
): null | string => {
  const key = SHORT_TOOL_LABELS[tool];

  return key === undefined ? null : t(key);
};

export const toolCallLabel = (t: Translate, tool: string): string => {
  if (isSearchTool(tool)) {
    return searchToolLabel(t, tool);
  }

  if (tool.includes('announcement')) {
    return t('toolLabel.announcements');
  }

  const match = DATA_TOOL_LABELS.find(([fragment]) => tool.includes(fragment));

  return t(match?.[1] ?? 'toolLabel.fallback');
};
