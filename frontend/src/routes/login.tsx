import { createFileRoute } from '@tanstack/react-router'
import { LoginPage } from '@/features/login/login-page'

export const Route = createFileRoute('/login')({
  staticData: { title: 'Вход' },
  component: LoginPage,
})
