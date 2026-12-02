import type { ComponentPropsWithRef } from 'react'
import clsx from 'clsx'

type PanelElement = 'div' | 'section' | 'article'

interface PanelProps extends ComponentPropsWithRef<'div'> {
  as?: PanelElement
}

export function Panel({ as: Tag = 'div', className, ...props }: PanelProps) {
  return <Tag className={clsx('border border-line bg-card', className)} {...props} />
}
