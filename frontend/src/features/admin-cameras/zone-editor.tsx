import {
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import { useSession, getSession } from '@/app/session'
import { can } from '@/entities/user/permissions'
import type { Camera } from '@/entities/camera/model'
import { useCreateZone, useUpdateZone } from '@/entities/camera/mutations'
import { useCameraZones, type CameraZone } from '@/entities/camera/use-camera-zones'
import { Button } from '@/shared/ui/button'
import { EmptyState } from '@/shared/ui/empty-state'
import { ErrorState } from '@/shared/ui/error-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { Panel } from '@/shared/ui/panel'
import { CameraPlayer } from '@/features/camera-player/camera-player'
import { cameraFormError } from './form-error'
import { FIELD_CLASS, FormError, FormField } from './camera-form-fields'

type Point = [number, number]
type EditorMode = 'view' | 'create' | 'edit'

const FRAME_WIDTH = 1000
const FRAME_HEIGHT = 562.5
const MAX_POINTS = 100

function fromPointer(
  event: Pick<ReactPointerEvent<SVGSVGElement>, 'currentTarget' | 'clientX' | 'clientY'>,
): Point {
  const bounds = event.currentTarget.getBoundingClientRect()
  const x = (event.clientX - bounds.left) / bounds.width
  const y = (event.clientY - bounds.top) / bounds.height
  return [Math.max(0, Math.min(1, x)), Math.max(0, Math.min(1, y))]
}

function toSvgPoints(points: readonly Point[]) {
  return points.map(([x, y]) => `${x * FRAME_WIDTH},${y * FRAME_HEIGHT}`).join(' ')
}

function ZonePolygon({
  zone,
  selected,
  selectable,
  onSelect,
}: {
  zone: CameraZone
  selected: boolean
  selectable: boolean
  onSelect: () => void
}) {
  return (
    <polygon
      points={toSvgPoints(zone.polygon as Point[])}
      fill={selected ? 'rgba(239, 81, 72, 0.26)' : 'rgba(95, 191, 143, 0.16)'}
      stroke={selected ? 'var(--color-accent)' : 'var(--color-green)'}
      strokeWidth={selected ? 4 : 3}
      vectorEffect="non-scaling-stroke"
      pointerEvents={selectable ? 'visiblePainted' : 'none'}
      onClick={
        selectable
          ? (event) => {
              event.stopPropagation()
              onSelect()
            }
          : undefined
      }
    />
  )
}

export function ZoneEditor({ camera }: { camera: Camera }) {
  const session = useSession()
  const canViewZones = session !== null && can(session.user, 'zones.view')
  const canManageZones = session !== null && can(session.user, 'zones.manage')
  const zones = useCameraZones(camera.id, canViewZones)
  const createZone = useCreateZone(camera.id)
  const updateZone = useUpdateZone(camera.id)
  const [frameAspectRatio, setFrameAspectRatio] = useState<number | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [expectedVersion, setExpectedVersion] = useState<number | null>(null)
  const [mode, setMode] = useState<EditorMode>('view')
  const [draftName, setDraftName] = useState('')
  const [draftPolygon, setDraftPolygon] = useState<Point[]>([])
  const [draggedPoint, setDraggedPoint] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  const selectedZone =
    zones.data?.find((zone) => zone.id === selectedId) ??
    (mode === 'view' && selectedId === null ? zones.data?.[0] : undefined)
  const staleDraft =
    mode === 'edit' && selectedZone !== undefined && selectedZone.version !== expectedVersion
  const missingDraftZone = mode === 'edit' && selectedZone === undefined
  const frameReady = frameAspectRatio !== null
  const canEditFrame = canManageZones && camera.enabled && frameReady
  const isSaving = createZone.isPending || updateZone.isPending

  function beginCreate() {
    setSelectedId(null)
    setExpectedVersion(null)
    setDraftName('')
    setDraftPolygon([])
    setMode('create')
    setError(null)
  }

  function beginEdit(zone: CameraZone) {
    setSelectedId(zone.id)
    setExpectedVersion(zone.version)
    setDraftName(zone.name)
    setDraftPolygon(zone.polygon.map((point) => [point[0] ?? 0, point[1] ?? 0]))
    setMode('edit')
    setError(null)
  }

  function cancelEdit() {
    setMode('view')
    setExpectedVersion(null)
    setDraftPolygon([])
    setDraggedPoint(null)
    setError(null)
  }

  function addPoint(event: ReactMouseEvent<SVGSVGElement>) {
    if (!canEditFrame || mode !== 'create' || draftPolygon.length >= MAX_POINTS) return
    setDraftPolygon((points) => [...points, fromPointer(event)])
  }

  function movePoint(event: ReactPointerEvent<SVGSVGElement>) {
    if (draggedPoint === null || mode !== 'edit') return
    const point = fromPointer(event)
    setDraftPolygon((points) =>
      points.map((current, index) => (index === draggedPoint ? point : current)),
    )
  }

  async function saveZone() {
    if (!canEditFrame || staleDraft || draftName.trim() === '' || draftPolygon.length < 3) return
    setError(null)
    const startedSession = getSession()
    if (!startedSession) return

    try {
      if (mode === 'create') {
        const zone = await createZone.mutateAsync({ name: draftName.trim(), polygon: draftPolygon })
        const currentSession = getSession()
        if (
          !currentSession ||
          currentSession.token !== startedSession.token ||
          currentSession.user.id !== startedSession.user.id ||
          !can(currentSession.user, 'zones.manage')
        ) {
          return
        }
        setSelectedId(zone.id)
      } else if (mode === 'edit' && selectedZone) {
        if (expectedVersion === null) return
        const updatedZone = await updateZone.mutateAsync({
          zoneId: selectedZone.id,
          body: {
            expected_version: expectedVersion,
            name: draftName.trim(),
            polygon: draftPolygon,
          },
        })
        const currentSession = getSession()
        if (
          !currentSession ||
          currentSession.token !== startedSession.token ||
          currentSession.user.id !== startedSession.user.id ||
          !can(currentSession.user, 'zones.manage')
        ) {
          return
        }
        setExpectedVersion(updatedZone.version)
      }
      setMode('view')
      setDraftPolygon([])
    } catch (cause) {
      const currentSession = getSession()
      if (currentSession?.token !== startedSession.token) return
      setError(cameraFormError(cause, 'Эта зона изменилась. Обновите список и повторите действие.'))
      void zones.refetch()
    }
  }

  async function toggleActive(zone: CameraZone) {
    if (!canManageZones) return
    setError(null)
    const startedSession = getSession()
    if (!startedSession) return

    try {
      await updateZone.mutateAsync({
        zoneId: zone.id,
        body: { expected_version: zone.version, active: !zone.active },
      })
    } catch (cause) {
      const currentSession = getSession()
      if (currentSession?.token !== startedSession.token) return
      setError(cameraFormError(cause, 'Эта зона изменилась. Обновите список и повторите действие.'))
      void zones.refetch()
    }
  }

  if (!canViewZones) return <EmptyState title="У вашей учетной записи нет доступа к зонам" />
  if (zones.isPending) return <LoadingState label="Загрузка зон" />
  if (zones.isError) {
    return <ErrorState message="Не удалось загрузить зоны" onRetry={() => void zones.refetch()} />
  }

  return (
    <div className="flex flex-col gap-5">
      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.7fr)_minmax(280px,0.8fr)]">
        <div className="flex min-w-0 flex-col gap-3">
          <CameraPlayer
            camera={camera}
            frameAspectRatio={frameAspectRatio}
            onFrameAspectRatioChange={setFrameAspectRatio}
            frameOverlay={
              frameReady ? (
                <svg
                  ref={svgRef}
                  viewBox={`0 0 ${FRAME_WIDTH} ${FRAME_HEIGHT}`}
                  preserveAspectRatio="none"
                  role="img"
                  aria-label="Границы зон в координатах кадра камеры"
                  className={`absolute inset-0 size-full ${mode === 'create' && canEditFrame ? 'pointer-events-auto cursor-crosshair' : 'pointer-events-none'} ${mode === 'edit' && canEditFrame ? 'touch-none' : ''}`}
                  onClick={addPoint}
                  onPointerMove={movePoint}
                  onPointerUp={() => setDraggedPoint(null)}
                  onPointerCancel={() => setDraggedPoint(null)}
                >
                  {zones.data.map((zone) =>
                    mode === 'edit' && zone.id === selectedId ? null : (
                      <ZonePolygon
                        key={zone.id}
                        zone={zone}
                        selected={zone.id === selectedZone?.id}
                        selectable={mode === 'view'}
                        onSelect={() => {
                          if (mode === 'view') setSelectedId(zone.id)
                        }}
                      />
                    ),
                  )}
                  {mode !== 'view' && draftPolygon.length > 0 ? (
                    <>
                      {draftPolygon.length >= 3 ? (
                        <polygon
                          points={toSvgPoints(draftPolygon)}
                          fill="rgba(239, 81, 72, 0.22)"
                          stroke="var(--color-accent)"
                          strokeWidth="4"
                          vectorEffect="non-scaling-stroke"
                          pointerEvents="none"
                        />
                      ) : (
                        <polyline
                          points={toSvgPoints(draftPolygon)}
                          fill="none"
                          stroke="var(--color-accent)"
                          strokeWidth="4"
                          vectorEffect="non-scaling-stroke"
                          pointerEvents="none"
                        />
                      )}
                      {draftPolygon.map(([x, y], index) => (
                        <circle
                          key={`${index}-${x}-${y}`}
                          cx={x * FRAME_WIDTH}
                          cy={y * FRAME_HEIGHT}
                          r="8"
                          fill="var(--color-accent-soft)"
                          stroke="var(--color-bg)"
                          strokeWidth="2"
                          vectorEffect="non-scaling-stroke"
                          pointerEvents={mode === 'edit' && canEditFrame ? 'auto' : 'none'}
                          className={mode === 'edit' && canEditFrame ? 'cursor-move' : ''}
                          onPointerDown={(event) => {
                            if (!canEditFrame || mode !== 'edit') return
                            event.stopPropagation()
                            svgRef.current?.setPointerCapture(event.pointerId)
                            setDraggedPoint(index)
                          }}
                        />
                      ))}
                    </>
                  ) : null}
                </svg>
              ) : (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-video/90 p-5 text-center text-[13px] leading-[1.5] text-secondary">
                  Подключите поток, чтобы увидеть фактические границы кадра и точно настроить зоны.
                </div>
              )
            }
          />
          {!frameReady ? (
            <p role="status" className="text-[12px] leading-[1.45] text-secondary">
              Рисование и редактирование доступны после получения размера видеокадра.
            </p>
          ) : mode === 'create' ? (
            <p className="text-[12px] leading-[1.45] text-secondary">
              Нажимайте на кадр, чтобы добавить вершины. Координаты сохраняются как доли ширины и
              высоты кадра.
            </p>
          ) : mode === 'edit' ? (
            <p className="text-[12px] leading-[1.45] text-secondary">
              Перетаскивайте вершины. Каждая координата остается в диапазоне от 0 до 1.
            </p>
          ) : null}
        </div>

        <Panel as="section" className="flex min-w-0 flex-col gap-4 p-4">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-[15px] font-semibold">Зоны камеры</h2>
            {canManageZones ? (
              <Button
                variant="secondary"
                onClick={beginCreate}
                disabled={!canEditFrame || isSaving}
              >
                Добавить зону
              </Button>
            ) : null}
          </div>

          {zones.data.length === 0 && mode === 'view' ? (
            <EmptyState title="Зоны не заданы" />
          ) : zones.data.length > 0 ? (
            <ul className="flex max-h-52 flex-col overflow-y-auto border-y border-line">
              {zones.data.map((zone) => (
                <li key={zone.id} className="border-b border-line last:border-b-0">
                  <button
                    type="button"
                    onClick={() => {
                      if (mode !== 'view') cancelEdit()
                      setSelectedId(zone.id)
                    }}
                    aria-pressed={selectedZone?.id === zone.id && mode === 'view'}
                    className="flex min-h-11 w-full cursor-pointer items-center justify-between gap-3 px-3 text-left text-[13px] text-ink-soft hover:bg-raised aria-pressed:bg-accent-tint"
                  >
                    <span className="truncate">{zone.name}</span>
                    <span className="flex-none text-secondary">
                      {zone.active ? 'Активна' : 'Отключена'}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          ) : null}

          {mode === 'view' && selectedZone ? (
            <div className="flex flex-col gap-3">
              <p className="text-[13px] text-secondary">Версия {selectedZone.version}</p>
              {canManageZones ? (
                <div className="flex flex-wrap gap-2">
                  <Button
                    variant="secondary"
                    onClick={() => beginEdit(selectedZone)}
                    disabled={!canEditFrame || isSaving}
                  >
                    Изменить зону
                  </Button>
                  <Button
                    variant="secondary"
                    onClick={() => void toggleActive(selectedZone)}
                    disabled={isSaving}
                  >
                    {selectedZone.active ? 'Отключить' : 'Включить'}
                  </Button>
                </div>
              ) : null}
            </div>
          ) : null}

          {mode !== 'view' ? (
            <div className="flex flex-col gap-4 border-t border-line pt-4">
              <h3 className="text-[14px] font-semibold">
                {mode === 'create' ? 'Новая зона' : 'Редактирование зоны'}
              </h3>
              <FormField id="zone-name" label="Название">
                <input
                  id="zone-name"
                  value={draftName}
                  maxLength={200}
                  onChange={(event) => setDraftName(event.target.value)}
                  className={FIELD_CLASS}
                />
              </FormField>
              <p className="text-[12px] text-secondary">
                Вершин: {draftPolygon.length} / {MAX_POINTS}
              </p>
              {mode === 'create' && draftPolygon.length > 0 ? (
                <Button
                  variant="secondary"
                  onClick={() => setDraftPolygon((points) => points.slice(0, -1))}
                  disabled={isSaving}
                >
                  Убрать последнюю вершину
                </Button>
              ) : null}
              {staleDraft && selectedZone ? (
                <div
                  role="alert"
                  className="flex flex-col gap-2 border border-amber-line bg-amber-tint px-3 py-3 text-[12px]"
                >
                  <span>
                    Эта зона изменилась после начала редактирования. Перезагрузка удалит текущий
                    черновик.
                  </span>
                  <Button
                    variant="secondary"
                    onClick={() => beginEdit(selectedZone)}
                    disabled={isSaving}
                  >
                    Загрузить актуальную версию
                  </Button>
                </div>
              ) : null}
              {missingDraftZone ? (
                <div
                  role="alert"
                  className="flex flex-col gap-2 border border-amber-line bg-amber-tint px-3 py-3 text-[12px]"
                >
                  <span>Эта зона больше не входит в список камеры.</span>
                  <Button
                    variant="secondary"
                    onClick={() => void zones.refetch()}
                    disabled={isSaving}
                  >
                    Обновить зоны
                  </Button>
                </div>
              ) : null}
              {error ? (
                <div role="alert" className="flex flex-col gap-2">
                  <FormError>{error}</FormError>
                  <Button
                    variant="secondary"
                    onClick={() => void zones.refetch()}
                    disabled={isSaving}
                  >
                    Обновить зоны
                  </Button>
                </div>
              ) : null}
              <div className="flex flex-wrap gap-2">
                <Button
                  onClick={() => void saveZone()}
                  disabled={
                    isSaving ||
                    !canEditFrame ||
                    staleDraft ||
                    missingDraftZone ||
                    draftName.trim() === '' ||
                    draftPolygon.length < 3
                  }
                >
                  {isSaving ? 'Сохранение...' : 'Сохранить зону'}
                </Button>
                <Button variant="secondary" onClick={cancelEdit} disabled={isSaving}>
                  Отмена
                </Button>
              </div>
            </div>
          ) : error ? (
            <div role="alert" className="flex flex-col gap-2">
              <FormError>{error}</FormError>
              <Button variant="secondary" onClick={() => void zones.refetch()} disabled={isSaving}>
                Обновить зоны
              </Button>
            </div>
          ) : null}
        </Panel>
      </div>
    </div>
  )
}
