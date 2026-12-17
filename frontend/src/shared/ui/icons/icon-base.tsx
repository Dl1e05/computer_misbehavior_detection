import type { ReactNode, SVGProps } from 'react'

export interface IconProps extends Omit<SVGProps<SVGSVGElement>, 'children'> {
  size?: number
}

interface IconBaseProps extends IconProps {
  children: ReactNode
}

export function IconBase({ size = 18, strokeWidth = 1.6, children, ...props }: IconBaseProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      {...props}
    >
      {children}
    </svg>
  )
}
