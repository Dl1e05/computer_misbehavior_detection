import clsx from 'clsx'

export type ButtonVariant = 'primary' | 'secondary'
export type ButtonSize = 'md' | 'lg'

interface ButtonStyleOptions {
  variant?: ButtonVariant
  size?: ButtonSize
}

export function buttonStyles({ variant = 'primary', size = 'md' }: ButtonStyleOptions = {}) {
  return clsx(
    'inline-flex cursor-pointer items-center justify-center gap-2 border px-[18px] disabled:cursor-not-allowed disabled:opacity-50',
    size === 'md' && 'min-h-11 text-[14px]',
    size === 'lg' && 'min-h-12 text-[15px]',
    variant === 'primary' &&
      'border-accent bg-accent font-semibold text-bg hover:border-accent-soft hover:bg-accent-soft',
    variant === 'secondary' &&
      'border-field bg-transparent font-medium text-ink hover:border-ink hover:text-ink',
  )
}
