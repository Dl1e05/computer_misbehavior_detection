import type { ReactNode } from 'react'

export const FIELD_CLASS =
  'min-h-11 w-full border border-field bg-bg px-3 text-[14px] text-ink outline-none focus:border-accent disabled:cursor-not-allowed disabled:opacity-50'

interface FormFieldProps {
  id: string
  label: string
  help?: string
  children: ReactNode
}

export function FormField({ id, label, help, children }: FormFieldProps) {
  return (
    <div className="flex flex-col gap-2">
      <label htmlFor={id} className="text-[13px] font-medium text-ink-soft">
        {label}
      </label>
      {children}
      {help ? <p className="text-[12px] leading-[1.45] text-secondary">{help}</p> : null}
    </div>
  )
}

export function FormError({ children }: { children: ReactNode }) {
  return (
    <p role="alert" className="border border-accent-line bg-accent-tint px-4 py-3 text-[13px]">
      {children}
    </p>
  )
}
