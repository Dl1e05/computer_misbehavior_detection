export class ApiResponseError extends Error {
  readonly status: number

  constructor(status: number) {
    super(`API request failed with status ${status}`)
    this.name = 'ApiResponseError'
    this.status = status
  }
}

export function responseErrorMessage(error: unknown, fallback: string): string {
  if (!(error instanceof ApiResponseError)) return fallback
  if (error.status === 401) return 'Сессия завершена. Войдите снова.'
  if (error.status === 403) return 'У вашей учетной записи нет доступа к инцидентам.'
  if (error.status === 404) return 'Инцидент не найден.'
  return fallback
}
