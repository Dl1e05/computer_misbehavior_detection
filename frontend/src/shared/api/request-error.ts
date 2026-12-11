function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

// Field paths of a backend 400 VALIDATION_ERROR: {"error": {"details": {"fields": [...]}}}
function validationFields(body: unknown): string[] {
  if (!isRecord(body) || !isRecord(body.error) || !isRecord(body.error.details)) return []
  const { fields } = body.error.details
  return Array.isArray(fields) ? fields.filter((field) => typeof field === 'string') : []
}

export class ApiResponseError extends Error {
  readonly status: number
  readonly fields: readonly string[]

  constructor(status: number, body?: unknown) {
    super(`API request failed with status ${status}`)
    this.name = 'ApiResponseError'
    this.status = status
    this.fields = validationFields(body)
  }
}

export function isResponseStatus(error: unknown, status: number): boolean {
  return error instanceof ApiResponseError && error.status === status
}

// fetch rejects with a TypeError when the request never got an answer
export function isNetworkError(error: unknown): boolean {
  return error instanceof TypeError
}

// A repeated 4xx gets the same answer, so only network and server failures are worth one more try
export function retryServerErrors(failureCount: number, error: Error): boolean {
  if (error instanceof ApiResponseError && error.status < 500) return false
  return failureCount < 1
}

export function responseErrorMessage(error: unknown, fallback: string): string {
  if (isNetworkError(error)) return 'Не удалось связаться с сервером. Проверьте подключение к сети.'
  if (!(error instanceof ApiResponseError)) return fallback
  if (error.status === 401) return 'Сессия завершена. Войдите снова.'
  if (error.status === 403) return 'У вашей учетной записи нет доступа к инцидентам.'
  if (error.status === 404) return 'Инцидент не найден.'
  return fallback
}
