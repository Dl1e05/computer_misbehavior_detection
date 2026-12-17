import type { ComponentPropsWithRef } from 'react'
import { createLink } from '@tanstack/react-router'
import clsx from 'clsx'
import { buttonStyles, type ButtonSize, type ButtonVariant } from './button-styles'

interface ButtonAnchorProps extends ComponentPropsWithRef<'a'> {
  variant?: ButtonVariant
  size?: ButtonSize
}

function ButtonAnchor({ variant, size, className, ...props }: ButtonAnchorProps) {
  return <a className={clsx(buttonStyles({ variant, size }), className)} {...props} />
}

export const ButtonLink = createLink(ButtonAnchor)
