import { ButtonLink } from './button-link'
import { EmptyState } from './empty-state'
import { PageHeader } from './page-header'

export function NotFoundPage() {
  return (
    <div className="flex w-full max-w-[1296px] flex-col gap-8">
      <PageHeader eyebrow="ОШИБКА 404" title="Страница не найдена" />
      <EmptyState
        title="Такого адреса нет в системе"
        description="Проверьте ссылку или вернитесь на главную."
        action={<ButtonLink to="/">На главную</ButtonLink>}
      />
    </div>
  )
}
