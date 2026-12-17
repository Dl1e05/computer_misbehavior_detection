import type { ReactNode } from 'react'
import { Button } from '@/shared/ui/button'
import { AlertCircleIcon, CameraIcon, PlayIcon } from '@/shared/ui/icons/icons'
import type { PlayerErrorReason, PlayerState } from './playback'

interface PlayerOverlayProps {
  state: PlayerState
  onRetry: () => void
  onResume: () => void
}

interface MessageProps {
  icon?: ReactNode
  title: string
  description?: string
  action?: ReactNode
}

const ERROR_TEXT = {
  unsupported: {
    title: 'Воспроизведение недоступно',
    description: 'Браузер не поддерживает WebRTC, который нужен для просмотра видео.',
  },
  unauthorized: {
    title: 'Нет доступа к видео',
    description: 'У вас нет прав на просмотр этой камеры.',
  },
  failed: {
    title: 'Не удалось воспроизвести видео',
    description: 'Повторная попытка выполняется автоматически.',
  },
} as const satisfies Record<PlayerErrorReason, { title: string; description: string }>

function Message({ icon, title, description, action }: MessageProps) {
  return (
    <div className="pointer-events-auto flex max-w-[420px] flex-col items-center gap-2.5">
      {icon}
      <span className="text-[16px] leading-[1.3] font-semibold">{title}</span>
      {description ? (
        <span className="text-[14px] leading-[1.55] text-secondary">{description}</span>
      ) : null}
      {action}
    </div>
  )
}

function RetryButton({ onClick }: { onClick: () => void }) {
  return (
    <Button variant="secondary" onClick={onClick}>
      Повторить
    </Button>
  )
}

function renderContent({ state, onRetry, onResume }: PlayerOverlayProps) {
  switch (state.kind) {
    case 'playing':
      return state.blocked ? (
        <Button onClick={onResume}>
          <PlayIcon />
          <span>Воспроизвести</span>
        </Button>
      ) : null
    case 'connecting':
      return (
        <Message
          icon={
            <span
              aria-hidden="true"
              className="size-5 rounded-dot border-2 border-line border-t-accent motion-safe:animate-spin"
            />
          }
          title="Подключение к камере"
        />
      )
    case 'reconnecting':
      return (
        <Message
          icon={
            <span
              aria-hidden="true"
              className="size-5 rounded-dot border-2 border-line border-t-amber motion-safe:animate-spin"
            />
          }
          title="Связь с камерой потеряна, переподключение"
          description={`Попытка ${state.attempt}`}
        />
      )
    case 'no-source':
      return (
        <Message
          icon={<CameraIcon size={28} className="text-muted" />}
          title="Нет видеосигнала"
          description="Камера не передает поток. Проверка повторяется каждые 10 секунд."
          action={<RetryButton onClick={onRetry} />}
        />
      )
    case 'disabled':
      return (
        <Message
          icon={<CameraIcon size={28} className="text-muted" />}
          title="Камера отключена администратором"
        />
      )
    case 'error':
      return (
        <Message
          icon={<AlertCircleIcon size={28} className="text-accent-soft" />}
          {...ERROR_TEXT[state.reason]}
          action={<RetryButton onClick={onRetry} />}
        />
      )
  }
}

export function PlayerOverlay(props: PlayerOverlayProps) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="pointer-events-none absolute inset-0 flex items-center justify-center p-6 text-center"
    >
      {renderContent(props)}
    </div>
  )
}
