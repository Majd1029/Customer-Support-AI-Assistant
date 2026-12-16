const SESSION_KEY = 'customerassist_current_user';

/** Authorization header for the signed-in user, or an empty object. */
export function authHeader(): Record<string, string> {
  try {
    const stored = JSON.parse(localStorage.getItem(SESSION_KEY) ?? 'null') as { token?: string } | null;
    return stored?.token ? { Authorization: `Bearer ${stored.token}` } : {};
  } catch {
    return {};
  }
}
