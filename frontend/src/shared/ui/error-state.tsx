import { Button } from './button'
import { AlertCircleIcon } from './icons/icons'

interface ErrorStateProps {
  message?: string
  onRetry: () => void
}

export function ErrorState({ message = 'Не удалось загрузить данные', onRetry }: ErrorStateProps) {
  return (
    <div
      role="alert"
      className="flex flex-col items-start gap-3 border border-accent-line bg-card px-6 py-8"
    >
      <div className="flex items-start gap-2.5 text-[14px] leading-normal">
        <AlertCircleIcon className="mt-0.5 flex-none text-accent-soft" />
        <span>{message}</span>
      </div>
      <Button variant="secondary" onClick={onRetry}>
        Повторить
      </Button>
    </div>
  )
}
