import type { ComponentPropsWithRef } from 'react'
import clsx from 'clsx'
import { buttonStyles, type ButtonSize, type ButtonVariant } from './button-styles'

interface ButtonProps extends ComponentPropsWithRef<'button'> {
  variant?: ButtonVariant
  size?: ButtonSize
}

export function Button({ variant, size, type = 'button', className, ...props }: ButtonProps) {
  return (
    <button type={type} className={clsx(buttonStyles({ variant, size }), className)} {...props} />
  )
}
