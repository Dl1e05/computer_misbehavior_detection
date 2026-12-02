import { createFileRoute } from '@tanstack/react-router'
import { PagePlaceholder } from '@/shared/ui/page-placeholder'

const TITLE = 'Обзор'

export const Route = createFileRoute('/_app/')({
  staticData: { title: TITLE },
  component: () => <PagePlaceholder eyebrow="ОПЕРАТИВНАЯ СВОДКА" title={TITLE} />,
})
