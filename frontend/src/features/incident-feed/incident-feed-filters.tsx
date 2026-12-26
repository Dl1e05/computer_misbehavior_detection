import { useEffect, useRef, useState, type ChangeEvent, type FocusEvent } from 'react'
import clsx from 'clsx'
import { useSession } from '@/app/session'
import { useCameras } from '@/entities/camera/use-cameras'
import { hasActiveFilters, type FeedFilters } from '@/entities/incident/feed-filters'
import { STATUS_LABEL, TYPE_LABEL } from '@/entities/incident/labels'
import { INCIDENT_STATUSES, INCIDENT_TYPES } from '@/entities/incident/model'
import { STATUS_STYLE } from '@/entities/incident/styles'
import { can } from '@/entities/user/permissions'
import { fromDateTimeLocalValue, toDateTimeLocalValue } from '@/shared/lib/datetime-local'
import { Button } from '@/shared/ui/button'
import { AlertCircleIcon } from '@/shared/ui/icons/icons'
import { Panel } from '@/shared/ui/panel'

const RANGE_ERROR_ID = 'feed-range-error'
const COMMIT_DELAY_MS = 600

const LABEL_CLASS = 'text-[12px] text-secondary'
const FIELD_CLASS =
  'min-h-11 w-full border bg-bg px-3 text-[14px] text-ink disabled:cursor-not-allowed disabled:opacity-50'

interface ChipGroupProps<T extends string> {
  legend: string
  options: readonly T[]
  selected: readonly T[] | undefined
  label: (option: T) => string
  dotClass?: (option: T) => string
  onChange: (selected: T[] | undefined) => void
}

function ChipGroup<T extends string>({
  legend,
  options,
  selected = [],
  label,
  dotClass,
  onChange,
}: ChipGroupProps<T>) {
  const toggle = (option: T) => {
    const next = options.filter((item) => (item === option) !== selected.includes(item))
    onChange(next.length > 0 ? next : undefined)
  }

  return (
    <fieldset className="flex min-w-0 flex-col gap-2">
      <legend className={clsx(LABEL_CLASS, 'mb-2')}>{legend}</legend>
      <div className="flex flex-wrap gap-2">
        {options.map((option) => (
          <label
            key={option}
            className="inline-flex min-h-10 cursor-pointer items-center gap-2 border border-field px-3 text-[13px] text-nav hover:border-ink has-checked:border-accent-line has-checked:bg-accent-tint has-checked:text-ink has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-accent"
          >
            <input
              type="checkbox"
              checked={selected.includes(option)}
              onChange={() => toggle(option)}
              className="peer sr-only"
            />
            <span
              aria-hidden="true"
              className="size-3 flex-none border border-field peer-checked:border-accent peer-checked:bg-accent"
            />
            {dotClass ? (
              <span
                aria-hidden="true"
                className={clsx('size-1.5 flex-none rounded-dot', dotClass(option))}
              />
            ) : null}
            <span>{label(option)}</span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}

interface DateTimeFieldProps {
  id: string
  label: string
  value: string | undefined
  invalid: boolean
  onCommit: (value: string | undefined) => void
}

// The browser fires change for every valid partial edit (typing a year digit by digit), so the
// value is applied once the user pauses or leaves the field
function DateTimeField({ id, label, value, invalid, onCommit }: DateTimeFieldProps) {
  const inputValue = toDateTimeLocalValue(value)
  const [draft, setDraft] = useState(inputValue)
  const [syncedValue, setSyncedValue] = useState(inputValue)
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)

  if (inputValue !== syncedValue) {
    setSyncedValue(inputValue)
    setDraft(inputValue)
  }

  useEffect(() => () => clearTimeout(timer.current), [])

  const commit = (next: string) => {
    clearTimeout(timer.current)
    if (next !== inputValue) onCommit(next === '' ? undefined : fromDateTimeLocalValue(next))
  }

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    const { value: next, validity } = event.currentTarget
    setDraft(next)
    clearTimeout(timer.current)
    // Half-typed input reads as empty but is not a request to clear the filter
    if (next === '' && validity.badInput) return
    timer.current = setTimeout(() => commit(next), COMMIT_DELAY_MS)
  }

  const handleBlur = (event: FocusEvent<HTMLInputElement>) => {
    if (event.currentTarget.validity.badInput) {
      clearTimeout(timer.current)
      setDraft(inputValue)
      return
    }
    commit(draft)
  }

  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={id} className={LABEL_CLASS}>
        {label}
      </label>
      <input
        id={id}
        type="datetime-local"
        value={draft}
        onChange={handleChange}
        onBlur={handleBlur}
        aria-invalid={invalid}
        aria-describedby={invalid ? RANGE_ERROR_ID : undefined}
        className={clsx(FIELD_CLASS, invalid ? 'border-accent' : 'border-field')}
      />
    </div>
  )
}

function CameraField({
  selected,
  onChange,
}: {
  selected: string | undefined
  onChange: (cameraId: string | undefined) => void
}) {
  const session = useSession()
  const canViewCameras = session !== null && can(session.user, 'cameras.view')
  const cameras = useCameras(canViewCameras)

  // Without the camera list the filter has no options, so it is not offered at all
  if (!canViewCameras || cameras.isError) return null

  const isListed = cameras.data?.some((camera) => camera.id === selected) ?? false

  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor="feed-camera" className={LABEL_CLASS}>
        Камера
      </label>
      <select
        id="feed-camera"
        value={selected ?? ''}
        disabled={cameras.isPending}
        onChange={(event) => onChange(event.target.value || undefined)}
        className={clsx(FIELD_CLASS, 'border-field')}
      >
        <option value="">Все камеры</option>
        {selected && !isListed ? <option value={selected}>Выбранная камера</option> : null}
        {cameras.data?.map((camera) => (
          <option key={camera.id} value={camera.id}>
            {camera.name} ({camera.code})
          </option>
        ))}
      </select>
    </div>
  )
}

function SortField({
  selected,
  onChange,
}: {
  selected: FeedFilters['sort']
  onChange: (sort: FeedFilters['sort']) => void
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor="feed-sort" className={LABEL_CLASS}>
        Порядок
      </label>
      <select
        id="feed-sort"
        value={selected ?? 'newest'}
        onChange={(event) => onChange(event.target.value === 'severity' ? 'severity' : undefined)}
        className={clsx(FIELD_CLASS, 'border-field')}
      >
        <option value="newest">Сначала новые</option>
        <option value="severity">Сначала критические</option>
      </select>
    </div>
  )
}

interface IncidentFeedFiltersProps {
  filters: FeedFilters
  rangeInvalid: boolean
  onChange: (patch: FeedFilters) => void
  onReset: () => void
}

export function IncidentFeedFilters({
  filters,
  rangeInvalid,
  onChange,
  onReset,
}: IncidentFeedFiltersProps) {
  return (
    <Panel as="section" aria-label="Фильтры журнала" className="flex flex-col gap-5 p-4 sm:p-5">
      <div className="grid gap-5 lg:grid-cols-[3fr_2fr]">
        <ChipGroup
          legend="Статус"
          options={INCIDENT_STATUSES}
          selected={filters.status}
          label={(status) => STATUS_LABEL[status]}
          dotClass={(status) => STATUS_STYLE[status].dot}
          onChange={(status) => onChange({ status })}
        />
        <ChipGroup
          legend="Тип события"
          options={INCIDENT_TYPES}
          selected={filters.incident_type}
          label={(type) => TYPE_LABEL[type]}
          onChange={(incident_type) => onChange({ incident_type })}
        />
      </div>

      <div className="grid items-end gap-4 sm:grid-cols-2 lg:grid-cols-[repeat(4,minmax(0,1fr))_auto]">
        <CameraField
          selected={filters.camera_id}
          onChange={(camera_id) => onChange({ camera_id })}
        />
        <DateTimeField
          id="feed-from"
          label="Начало периода"
          value={filters.from}
          invalid={rangeInvalid}
          onCommit={(from) => onChange({ from })}
        />
        <DateTimeField
          id="feed-to"
          label="Конец периода"
          value={filters.to}
          invalid={rangeInvalid}
          onCommit={(to) => onChange({ to })}
        />
        <SortField selected={filters.sort} onChange={(sort) => onChange({ sort })} />
        <Button
          variant="secondary"
          className="justify-self-start"
          disabled={!hasActiveFilters(filters)}
          onClick={onReset}
        >
          Сбросить фильтры
        </Button>
      </div>

      {rangeInvalid ? (
        <p
          id={RANGE_ERROR_ID}
          role="alert"
          className="flex items-start gap-2.5 text-[14px] leading-normal text-accent-soft"
        >
          <AlertCircleIcon className="mt-0.5 flex-none" />
          <span>Начало периода позже его конца. Измените даты, чтобы увидеть инциденты.</span>
        </p>
      ) : null}
    </Panel>
  )
}
