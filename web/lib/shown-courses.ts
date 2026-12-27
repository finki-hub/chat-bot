import type { MyUIMessage } from '@/lib/api-types';

import { selectCourses } from '@/lib/course-widget';
import { answerText, lastText } from '@/lib/message-parts';
import { parseWidgets } from '@/lib/widgets';

const NONE: ReadonlySet<string> = new Set();

// For each answer, the courses whose cards already stand higher in the
// conversation.
export const coursesShownBefore = (
  messages: readonly MyUIMessage[],
): ReadonlyMap<string, ReadonlySet<string>> => {
  const before = new Map<string, ReadonlySet<string>>();
  let shown = NONE;

  for (const [index, message] of messages.entries()) {
    const widgets = message.metadata?.widgets;

    if (message.role !== 'assistant' || !Array.isArray(widgets)) {
      continue;
    }

    before.set(message.id, shown);

    const answer = answerText(message)?.trim() ?? '';

    // A stopped answer without text shows no cards.
    if (answer === '') {
      continue;
    }

    const previous = messages[index - 1];
    const courses = selectCourses(parseWidgets(widgets), {
      answer,
      question:
        previous?.role === 'user' ? (lastText(previous) ?? '') : undefined,
    });

    if (courses.length > 0) {
      shown = new Set([...shown, ...courses.map((course) => course.name)]);
    }
  }

  return before;
};
