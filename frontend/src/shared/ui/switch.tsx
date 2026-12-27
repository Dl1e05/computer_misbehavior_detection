import type { ReactNode } from 'react'
import clsx from 'clsx'

interface SwitchProps {
  checked: boolean
  onChange: (checked: boolean) => void
  label: string
  description?: ReactNode
  disabled?: boolean
  busy?: boolean
}

export function Switch({ checked, onChange, label, description, disabled, busy }: SwitchProps) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-busy={busy}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className="group flex min-h-11 w-full cursor-pointer items-center justify-between gap-4 bg-transparent py-2 text-left disabled:cursor-not-allowed"
    >
      <span className="flex min-w-0 flex-col gap-0.5">
        <span
          className={clsx(
            'text-[14px] font-medium transition-colors',
            checked ? 'text-ink' : 'text-secondary',
          )}
        >
          {label}
        </span>
        {description ? (
          <span className="text-[12px] leading-[1.45] text-muted">{description}</span>
        ) : null}
      </span>
      <span
        aria-hidden="true"
        className={clsx(
          'relative h-5 w-9 flex-none border transition-colors duration-200 motion-reduce:transition-none',
          checked ? 'border-accent bg-accent-tint' : 'border-field bg-bg',
          !disabled && !checked && 'group-hover:border-ink',
          disabled && 'opacity-50',
          busy && 'animate-live-pulse',
        )}
      >
        <span
          className={clsx(
            'absolute top-[3px] left-[3px] size-3 transition-[translate,background-color] duration-200 motion-reduce:transition-none',
            checked ? 'translate-x-4 bg-accent' : 'bg-muted',
          )}
        />
      </span>
    </button>
  )
}
