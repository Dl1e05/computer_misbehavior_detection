import { QueryClient, type Query } from '@tanstack/react-query'

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      retry: 1,
    },
  },
})

// Anonymous data that does not depend on who is logged in
const PUBLIC_QUERY_ROOTS = new Set<unknown>(['health'])

function isUserScoped(query: Query): boolean {
  return !PUBLIC_QUERY_ROOTS.has(query.queryKey[0])
}

// Everything except the explicitly public roots, so a new feature cannot leak data between users by default
export function clearUserQueries(): void {
  void queryClient.cancelQueries({ predicate: isUserScoped })
  queryClient.removeQueries({ predicate: isUserScoped })
}
