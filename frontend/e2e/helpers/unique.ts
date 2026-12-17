/** Stable unique label for E2E fixtures that create/delete rows. */
export function uniqueLabel(prefix: string): string {
  const stamp = Date.now().toString(36);
  const rand = Math.random().toString(36).slice(2, 7);
  return `${prefix}-${stamp}-${rand}`;
}
