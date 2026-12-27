import type { ReactNode } from 'react'
import clsx from 'clsx'
import { EmptyState } from '@/shared/ui/empty-state'
import { LoadingState } from '@/shared/ui/loading-state'
import { Switch } from '@/shared/ui/switch'
import { LAYERS, type Layers } from './layers'
import type { LiveAnalytics } from './use-live-analytics'

interface AnalyticsPanelProps {
  enabled: boolean
  analytics: LiveAnalytics
  layers: Layers
  onToggleLayer: (id: keyof Layers) => void
}

function Section({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <section className="border-t border-line py-4 first:border-t-0">
      <h2 className="text-[13px] font-semibold text-ink-soft">{title}</h2>
      {note ? <p className="mt-1 text-[12px] leading-[1.45] text-muted">{note}</p> : null}
      <div className="mt-2">{children}</div>
    </section>
  )
}

export function AnalyticsPanel({ enabled, analytics, layers, onToggleLayer }: AnalyticsPanelProps) {
  const { connection, problem, state, names, setNames, pendingModel, switchError, setModel } =
    analytics

  if (!enabled) {
    return (
      <div className="pt-3">
        <EmptyState title="Камера отключена" description="Включите ее, чтобы модели заработали." />
      </div>
    )
  }
  if (!state && connection === 'connecting') return <LoadingState label="Подключение к аналитике" />
  if (!state) {
    return (
      <div className="pt-3">
        <EmptyState
          title={problem ?? 'Узел аналитики не отвечает'}
          description="Видео работает и без него. Подключимся сами, как только узел ответит."
        />
      </div>
    )
  }

  const online = connection === 'online'
  const stopped = state.models.filter((model) => !model.on)

  return (
    <div>
      {!online ? (
        <p role="status" className="mt-4 border border-amber-line px-3 py-2 text-[12px] text-amber">
          Связь с аналитикой потеряна, переподключаемся.
        </p>
      ) : null}

      <Section
        title="Модели этой камеры"
        note={state.can_manage ? undefined : 'Включает и выключает администратор.'}
      >
        {state.models.map((model) => (
          <Switch
            key={model.id}
            label={model.title}
            description={model.available ? model.hint : `Недоступна: ${model.reason ?? ''}`}
            checked={model.on && model.available}
            busy={pendingModel === model.id}
            disabled={!state.can_manage || !model.available || !online || pendingModel !== null}
            onChange={(on) => setModel(model.id, on)}
          />
        ))}
        {stopped.length > 0 ? (
          <p className="mt-2 border border-amber-line bg-amber-tint px-3 py-2 text-[12px] leading-[1.45] text-amber">
            Тревог с этой камеры не будет: {stopped.map((model) => model.title).join(', ')}.
          </p>
        ) : null}
        {switchError ? (
          <p role="alert" className="mt-2 text-[12px] leading-[1.45] text-accent-soft">
            {switchError}
          </p>
        ) : null}
      </Section>

      <Section title="Имена в эфире" note="Демонстрация: ничего не сохраняется.">
        <Switch
          label={names ? 'С именами' : 'Без имён'}
          description={
            state.names.reason ?? 'Только люди, которые дали согласие. Остальные без имени.'
          }
          checked={names}
          disabled={!state.names.available || !online}
          onChange={setNames}
        />
      </Section>

      <Section title="Показывать на видео" note="Только на вашем экране, на тревоги не влияет.">
        <div className="flex flex-wrap gap-2 pt-1">
          {LAYERS.map(({ id, label }) => (
            <button
              key={id}
              type="button"
              aria-pressed={layers[id]}
              disabled={!layers.visible}
              onClick={() => onToggleLayer(id)}
              className={clsx(
                'min-h-9 cursor-pointer border px-3 text-[13px] transition-colors disabled:cursor-not-allowed disabled:opacity-50',
                layers[id]
                  ? 'border-accent-line bg-accent-tint text-ink'
                  : 'border-field bg-transparent text-nav enabled:hover:border-ink',
              )}
            >
              {label}
            </button>
          ))}
        </div>
      </Section>
    </div>
  )
}
