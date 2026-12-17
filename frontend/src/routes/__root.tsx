import { useEffect } from 'react'
import { createRootRouteWithContext, Outlet, useMatches } from '@tanstack/react-router'
import type { RouterContext } from '@/app/router-context'

function DocumentTitle() {
  const title = useMatches({
    select: (matches) => matches.findLast((match) => match.staticData.title)?.staticData.title,
  })

  useEffect(() => {
    document.title = title ? `Crimetor - ${title}` : 'Crimetor'
  }, [title])

  return null
}

function RootLayout() {
  return (
    <>
      <DocumentTitle />
      <Outlet />
    </>
  )
}

export const Route = createRootRouteWithContext<RouterContext>()({
  component: RootLayout,
})
