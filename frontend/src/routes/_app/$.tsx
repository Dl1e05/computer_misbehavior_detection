import { createFileRoute } from '@tanstack/react-router'
import { NotFoundPage } from '@/shared/ui/not-found-page'

export const Route = createFileRoute('/_app/$')({
  staticData: { title: 'Страница не найдена' },
  component: NotFoundPage,
})
