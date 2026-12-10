import { useState, type FormEvent } from 'react'
import { Link } from '@tanstack/react-router'
import { getSession, useSession } from '@/app/session'
import { CAMERA_SOURCE_TYPE_LABEL, CAMERA_STATUS_LABEL } from '@/entities/camera/labels'
import { CAMERA_SOURCE_TYPES, type Camera } from '@/entities/camera/model'
import { useUpdateCamera } from '@/entities/camera/mutations'
import { useCameras } from '@/entities/camera/use-cameras'
import { can } from '@/entities/user/permissions'
import { Button } from '@/shared/ui/button'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { PageHeader } from '@/shared/ui/page-header'
import { Panel } from '@/shared/ui/panel'
import { cameraFormError } from './form-error'
import { FIELD_CLASS, FormField } from './camera-form-fields'
import { ZoneEditor } from './zone-editor'

type Tab = 'settings' | 'zones'

function hasSameSession(
  started: ReturnType<typeof getSession>,
  current: ReturnType<typeof getSession>,
  permission: 'cameras.manage' | 'zones.manage',
) {
  return Boolean(
    started &&
    current &&
    current.token === started.token &&
    current.user.id === started.user.id &&
    can(current.user, permission),
  )
}

function CameraSettings({
  camera,
  onReload,
}: {
  camera: Camera
  onReload: () => Promise<Camera | null>
}) {
  const [baseline, setBaseline] = useState(camera)
  const [expectedVersion, setExpectedVersion] = useState(camera.version)
  const [name, setName] = useState(camera.name)
  const [sourceType, setSourceType] = useState(camera.source_type)
  const [sourceRef, setSourceRef] = useState('')
  const [secretRef, setSecretRef] = useState('')
  const [removeSecretRef, setRemoveSecretRef] = useState(false)
  const [enabled, setEnabled] = useState(camera.enabled)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const updateCamera = useUpdateCamera()

  const stale = camera.version > expectedVersion

  function loadLatest(latest: Camera) {
    setBaseline(latest)
    setExpectedVersion(latest.version)
    setName(latest.name)
    setSourceType(latest.source_type)
    setSourceRef('')
    setSecretRef('')
    setRemoveSecretRef(false)
    setEnabled(latest.enabled)
    setError(null)
    setNotice(null)
  }

  async function reloadLatest() {
    try {
      const latest = await onReload()
      if (latest) loadLatest(latest)
      else setError('Не удалось обновить данные камеры.')
    } catch {
      setError('Не удалось обновить данные камеры.')
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError(null)
    setNotice(null)

    const body: {
      expected_version: number
      name?: string
      source_type?: (typeof CAMERA_SOURCE_TYPES)[number]
      source_ref?: string
      secret_ref?: string | null
      enabled?: boolean
    } = { expected_version: expectedVersion }
    const nextName = name.trim()
    const nextSourceRef = sourceRef.trim()
    const nextSecretRef = secretRef.trim()
    if (nextName !== baseline.name) body.name = nextName
    if (sourceType !== baseline.source_type) body.source_type = sourceType
    if (nextSourceRef !== '') body.source_ref = nextSourceRef
    if (nextSecretRef !== '') body.secret_ref = nextSecretRef
    else if (removeSecretRef) body.secret_ref = null
    if (enabled !== baseline.enabled) body.enabled = enabled

    if (Object.keys(body).length === 1) {
      setError('Нет изменений для сохранения.')
      return
    }

    const startedSession = getSession()
    if (!startedSession) return
    try {
      const updatedCamera = await updateCamera.mutateAsync({ cameraId: camera.id, body })
      if (!hasSameSession(startedSession, getSession(), 'cameras.manage')) return
      loadLatest(updatedCamera)
      setNotice('Изменения сохранены.')
    } catch (cause) {
      if (!hasSameSession(startedSession, getSession(), 'cameras.manage')) return
      setError(
        cameraFormError(cause, 'Эта камера изменилась. Обновите страницу перед сохранением.'),
      )
    }
  }

  return (
    <Panel as="section" className="px-5 py-5 sm:px-7 sm:py-7">
      <form onSubmit={(event) => void submit(event)} className="flex flex-col gap-5">
        <div className="grid gap-5 sm:grid-cols-2">
          <FormField id="camera-code" label="Код">
            <input id="camera-code" value={baseline.code} disabled className={FIELD_CLASS} />
          </FormField>
          <FormField id="camera-version" label="Версия">
            <input id="camera-version" value={expectedVersion} disabled className={FIELD_CLASS} />
          </FormField>
        </div>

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
          label={sourceType === 'rtsp' ? 'Новый адрес RTSP-потока' : 'Новый путь к видеофайлу'}
          help="Источник не возвращается API, поэтому текущее значение скрыто. Оставьте поле пустым, чтобы не менять его. Не добавляйте логин или пароль."
        >
          <input
            id="camera-source-ref"
            name="source_ref"
            maxLength={2000}
            autoComplete="off"
            value={sourceRef}
            onChange={(event) => setSourceRef(event.target.value)}
            className={FIELD_CLASS}
          />
        </FormField>

        <FormField
          id="camera-secret-ref"
          label="Новое имя переменной для пароля"
          help="Ссылка на учетные данные не возвращается API. Введите имя переменной media-сервера, не сам пароль."
        >
          <input
            id="camera-secret-ref"
            name="secret_ref"
            maxLength={128}
            autoComplete="off"
            value={secretRef}
            onChange={(event) => {
              setSecretRef(event.target.value)
              if (event.target.value !== '') setRemoveSecretRef(false)
            }}
            className={FIELD_CLASS}
          />
        </FormField>

        <label className="flex min-h-11 items-center gap-3 text-[13px] text-ink-soft">
          <input
            type="checkbox"
            checked={removeSecretRef}
            onChange={(event) => {
              setRemoveSecretRef(event.target.checked)
              if (event.target.checked) setSecretRef('')
            }}
            className="size-4 accent-accent"
          />
          Удалить ссылку на сохраненные учетные данные
        </label>

        <label className="flex min-h-11 items-center gap-3 text-[13px] text-ink-soft">
          <input
            type="checkbox"
            checked={enabled}
            onChange={(event) => setEnabled(event.target.checked)}
            className="size-4 accent-accent"
          />
          Камера включена
        </label>

        {stale ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 border border-amber-line bg-amber-tint px-4 py-3 text-[13px]"
          >
            <span>
              Камера изменилась после начала редактирования. Загрузка актуальной версии удалит
              текущий черновик.
            </span>
            <Button
              variant="secondary"
              onClick={() => void reloadLatest()}
              disabled={updateCamera.isPending}
            >
              Загрузить актуальную версию
            </Button>
          </div>
        ) : null}
        {error ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 border border-accent-line bg-accent-tint px-4 py-3 text-[13px]"
          >
            <span>{error}</span>
            <Button
              variant="secondary"
              onClick={() => void reloadLatest()}
              disabled={updateCamera.isPending}
            >
              Загрузить актуальные данные
            </Button>
          </div>
        ) : null}
        {notice ? (
          <p role="status" className="text-[13px] text-green">
            {notice}
          </p>
        ) : null}

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <Button type="submit" disabled={updateCamera.isPending || stale}>
            {updateCamera.isPending ? 'Сохранение...' : 'Сохранить изменения'}
          </Button>
          <span className="text-[12px] text-secondary">
            Текущий статус: {camera.enabled ? CAMERA_STATUS_LABEL[camera.status] : 'Отключена'}
          </span>
        </div>
      </form>
    </Panel>
  )
}

function CameraEditor({
  camera,
  reloadCamera,
}: {
  camera: Camera
  reloadCamera: () => Promise<Camera | null>
}) {
  const session = useSession()
  const canViewZones = session !== null && can(session.user, 'zones.view')
  const [tab, setTab] = useState<Tab>('settings')

  return (
    <div className="flex w-full max-w-[1100px] flex-col gap-6">
      <PageHeader
        eyebrow="КАМЕРА"
        title={camera.name}
        subtitle={camera.code}
        actions={
          <Link
            to="/admin/cameras"
            className="inline-flex min-h-11 items-center px-3 text-[14px] text-nav hover:text-ink"
          >
            К списку камер
          </Link>
        }
      />

      <div
        role="group"
        aria-label="Разделы настройки камеры"
        className="flex gap-1 border-b border-line"
      >
        <button
          type="button"
          aria-pressed={tab === 'settings'}
          onClick={() => setTab('settings')}
          className="-mb-px min-h-11 cursor-pointer border-b-2 border-transparent px-4 text-[14px] font-medium text-nav aria-pressed:border-accent aria-pressed:text-ink"
        >
          Параметры камеры
        </button>
        {canViewZones ? (
          <button
            type="button"
            aria-pressed={tab === 'zones'}
            onClick={() => setTab('zones')}
            className="-mb-px min-h-11 cursor-pointer border-b-2 border-transparent px-4 text-[14px] font-medium text-nav aria-pressed:border-accent aria-pressed:text-ink"
          >
            Зоны
          </button>
        ) : null}
      </div>

      {tab === 'settings' ? (
        <CameraSettings key={camera.id} camera={camera} onReload={reloadCamera} />
      ) : null}
      {tab === 'zones' && canViewZones ? <ZoneEditor camera={camera} /> : null}
    </div>
  )
}

export function EditCameraPage({ cameraId }: { cameraId: string }) {
  const cameras = useCameras(true)

  if (cameras.isPending) return <LoadingState label="Загрузка камеры" />
  if (cameras.isError) {
    return (
      <ErrorState message="Не удалось загрузить камеру" onRetry={() => void cameras.refetch()} />
    )
  }

  const camera = cameras.data.find((item) => item.id === cameraId)
  if (!camera) {
    return (
      <div className="flex w-full max-w-[880px] flex-col gap-6">
        <PageHeader eyebrow="КАМЕРА" title="Камера не найдена" />
        <EmptyState
          title="Такой камеры нет в системе"
          action={
            <Link to="/admin/cameras" className="text-accent-soft hover:text-ink">
              К списку камер
            </Link>
          }
        />
      </div>
    )
  }

  async function reloadCamera() {
    const result = await cameras.refetch()
    return result.data?.find((item) => item.id === cameraId) ?? null
  }

  return <CameraEditor key={camera.id} camera={camera} reloadCamera={reloadCamera} />
}
