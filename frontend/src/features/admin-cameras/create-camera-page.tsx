import { useState, type FormEvent } from 'react'
import { Link, useNavigate } from '@tanstack/react-router'
import { CAMERA_SOURCE_TYPES } from '@/entities/camera/model'
import { CAMERA_SOURCE_TYPE_LABEL } from '@/entities/camera/labels'
import { can } from '@/entities/user/permissions'
import { getSession } from '@/app/session'
import { useCreateCamera } from '@/entities/camera/mutations'
import { Button } from '@/shared/ui/button'
import { PageHeader } from '@/shared/ui/page-header'
import { Panel } from '@/shared/ui/panel'
import { cameraFormError } from './form-error'
import { FIELD_CLASS, FormError, FormField } from './camera-form-fields'

const CODE_PATTERN = '^[A-Za-z0-9][A-Za-z0-9._\\-]{0,63}$'

export function CreateCameraPage() {
  const [code, setCode] = useState('')
  const [name, setName] = useState('')
  const [sourceType, setSourceType] = useState<(typeof CAMERA_SOURCE_TYPES)[number]>('rtsp')
  const [sourceRef, setSourceRef] = useState('')
  const [secretRef, setSecretRef] = useState('')
  const [error, setError] = useState<string | null>(null)
  const createCamera = useCreateCamera()
  const navigate = useNavigate()

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError(null)
    const startedSession = getSession()
    if (!startedSession) return

    try {
      const camera = await createCamera.mutateAsync({
        code: code.trim(),
        name: name.trim(),
        source_type: sourceType,
        source_ref: sourceRef.trim(),
        secret_ref: secretRef.trim() || null,
      })

      const currentSession = getSession()
      if (
        currentSession?.token !== startedSession.token ||
        currentSession.user.id !== startedSession.user.id ||
        !can(currentSession.user, 'cameras.manage')
      ) {
        return
      }
      await navigate({ to: '/admin/cameras/$cameraId', params: { cameraId: camera.id } })
    } catch (cause) {
      const currentSession = getSession()
      if (currentSession?.token !== startedSession.token) return
      setError(cameraFormError(cause, 'Камера с таким кодом уже существует.'))
    }
  }

  return (
    <div className="flex w-full max-w-[880px] flex-col gap-6">
      <PageHeader eyebrow="АДМИНИСТРИРОВАНИЕ" title="Добавить камеру" />
      <Panel as="section" className="px-5 py-5 sm:px-7 sm:py-7">
        <form onSubmit={(event) => void submit(event)} className="flex flex-col gap-5">
          <FormField
            id="camera-code"
            label="Код"
            help="До 64 символов: латинские буквы, цифры, точка, дефис или подчеркивание."
          >
            <input
              id="camera-code"
              name="code"
              required
              maxLength={64}
              pattern={CODE_PATTERN}
              autoComplete="off"
              value={code}
              onChange={(event) => setCode(event.target.value)}
              className={FIELD_CLASS}
            />
          </FormField>

          <FormField id="camera-name" label="Название">
            <input
              id="camera-name"
              name="name"
              required
              maxLength={200}
              value={name}
              onChange={(event) => setName(event.target.value)}
              className={FIELD_CLASS}
            />
          </FormField>

          <FormField id="camera-source-type" label="Тип источника">
            <select
              id="camera-source-type"
              name="source_type"
              value={sourceType}
              onChange={(event) => setSourceType(event.target.value as typeof sourceType)}
              className={FIELD_CLASS}
            >
              {CAMERA_SOURCE_TYPES.map((value) => (
                <option key={value} value={value}>
                  {CAMERA_SOURCE_TYPE_LABEL[value]}
                </option>
              ))}
            </select>
          </FormField>

          <FormField
            id="camera-source-ref"
            label={sourceType === 'rtsp' ? 'Адрес RTSP-потока' : 'Путь к видеофайлу'}
            help="Не добавляйте в адрес логин или пароль. Для учетных данных укажите ниже имя переменной окружения media-сервера."
          >
            <input
              id="camera-source-ref"
              name="source_ref"
              required
              maxLength={2000}
              autoComplete="off"
              value={sourceRef}
              onChange={(event) => setSourceRef(event.target.value)}
              className={FIELD_CLASS}
            />
          </FormField>

          <FormField
            id="camera-secret-ref"
            label="Имя переменной для пароля (необязательно)"
            help="Введите имя переменной в media-сервере, не сам пароль."
          >
            <input
              id="camera-secret-ref"
              name="secret_ref"
              maxLength={128}
              autoComplete="off"
              value={secretRef}
              onChange={(event) => setSecretRef(event.target.value)}
              className={FIELD_CLASS}
            />
          </FormField>

          {error ? <FormError>{error}</FormError> : null}

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Button type="submit" disabled={createCamera.isPending}>
              {createCamera.isPending ? 'Сохранение...' : 'Добавить камеру'}
            </Button>
            <Link
              to="/admin/cameras"
              className="inline-flex min-h-11 items-center px-3 text-[14px] text-nav hover:text-ink"
            >
              Отмена
            </Link>
          </div>
        </form>
      </Panel>
    </div>
  )
}
