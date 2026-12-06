import { useState, type SubmitEvent } from 'react'
import clsx from 'clsx'
import { useNavigate } from '@tanstack/react-router'
import { setSession } from '@/app/session'
import { apiClient } from '@/shared/api/client'
import { Button } from '@/shared/ui/button'
import { AlertCircleIcon, EyeIcon, EyeOffIcon } from '@/shared/ui/icons/icons'

const ERROR_ID = 'login-error'

interface LoginFormProps {
  incidentId?: string
}

function LoginError({ message }: { message: string }) {
  return (
    <div
      id={ERROR_ID}
      role="alert"
      className="flex items-start gap-2.5 border border-accent-line bg-accent-tint px-3.5 py-3 text-[14px] leading-normal text-ink"
    >
      <AlertCircleIcon className="mt-0.5 flex-none text-accent-soft" />
      <span>{message}</span>
    </div>
  )
}

export function LoginForm({ incidentId }: LoginFormProps) {
  const [passwordVisible, setPasswordVisible] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string>()
  const [isSubmitting, setIsSubmitting] = useState(false)
  const navigate = useNavigate()
  const hasError = Boolean(errorMessage)

  const fieldClass = clsx(
    'min-h-11 w-full border bg-bg px-3 text-[14px] text-ink',
    hasError ? 'border-accent' : 'border-field',
  )
  const fieldA11y = {
    'aria-invalid': hasError,
    'aria-describedby': hasError ? ERROR_ID : undefined,
  }

  const handleSubmit = async (event: SubmitEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (isSubmitting) return

    const formData = new FormData(event.currentTarget)
    const login = String(formData.get('login') ?? '')
    const password = String(formData.get('password') ?? '')
    setErrorMessage(undefined)
    setIsSubmitting(true)

    try {
      const result = await apiClient.POST('/api/v1/auth/login', {
        body: { login, password },
      })

      if (result.response.status === 401) {
        setErrorMessage('Неверный логин или пароль.')
        return
      }
      if (!result.response.ok || result.data === undefined) {
        setErrorMessage('Не удалось войти. Попробуйте еще раз.')
        return
      }

      const accepted = setSession({
        token: result.data.token,
        expiresAt: result.data.expires_at,
        user: result.data.user,
      })
      if (!accepted) {
        setErrorMessage('Сервер вернул недействительную сессию. Попробуйте еще раз.')
        return
      }

      if (incidentId) {
        await navigate({
          to: '/incidents/$incidentId',
          params: { incidentId },
          replace: true,
        })
      } else {
        await navigate({ to: '/incidents', replace: true })
      }
    } catch {
      setErrorMessage('Не удалось связаться с сервером. Попробуйте еще раз.')
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-2">
        <h1 className="text-[24px] leading-[1.2] font-semibold tracking-[-.01em]">
          Вход в систему
        </h1>
        <p className="text-[14px] leading-[1.55] text-secondary">
          Используйте логин и пароль, которые выдал администратор.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="flex flex-col gap-6">
        {errorMessage ? <LoginError message={errorMessage} /> : null}

        <div role="group" aria-label="Данные для входа" className="flex flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <label htmlFor="login-username" className="text-[12px] text-secondary">
              Логин
            </label>
            <input
              id="login-username"
              type="text"
              name="login"
              autoComplete="username"
              placeholder="Например, a.kim"
              required
              className={fieldClass}
              {...fieldA11y}
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="login-password" className="text-[12px] text-secondary">
              Пароль
            </label>
            <div className="relative">
              <input
                id="login-password"
                type={passwordVisible ? 'text' : 'password'}
                name="password"
                autoComplete="current-password"
                placeholder="Введите пароль"
                required
                className={clsx(fieldClass, 'pr-12')}
                {...fieldA11y}
              />
              <button
                type="button"
                aria-label={passwordVisible ? 'Скрыть пароль' : 'Показать пароль'}
                aria-controls="login-password"
                onClick={() => setPasswordVisible((visible) => !visible)}
                className="absolute top-0 right-0 flex size-11 cursor-pointer items-center justify-center text-nav"
              >
                {passwordVisible ? <EyeOffIcon size={20} /> : <EyeIcon size={20} />}
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-4">
          <Button type="submit" size="lg" className="w-full" disabled={isSubmitting}>
            {isSubmitting ? 'Вход...' : 'Войти'}
          </Button>
          <p className="text-[13px] leading-[1.55] text-secondary">
            Забыли пароль или нет доступа? Обратитесь к администратору системы.
          </p>
        </div>
      </form>
    </div>
  )
}
