import { ApiResponseError, isNetworkError } from '@/shared/api/request-error'

export function cameraFormError(error: unknown, conflictMessage: string): string {
  if (isNetworkError(error)) return 'Не удалось связаться с сервером. Проверьте подключение к сети.'
  if (!(error instanceof ApiResponseError)) return 'Не удалось сохранить изменения.'

  if (error.status === 400 || error.status === 422) {
    return 'Сервер отклонил данные. Проверьте поля и попробуйте еще раз.'
  }
  if (error.status === 401) return 'Сессия завершена. Войдите снова.'
  if (error.status === 403) return 'У вашей учетной записи нет доступа к этому действию.'
  if (error.status === 404) return 'Камера или зона не найдена.'
  if (error.status === 409) return conflictMessage
  return 'Не удалось сохранить изменения.'
}
