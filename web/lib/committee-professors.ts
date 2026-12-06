import type { Professor } from '@/lib/committee-types';

export const findProfessor = (
  name: string,
  professors: Professor[],
): Professor | undefined =>
  professors.find((professor) => professor.name === name);
