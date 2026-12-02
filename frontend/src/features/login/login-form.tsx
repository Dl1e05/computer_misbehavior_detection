import { useState, type SubmitEvent } from 'react'
import clsx from 'clsx'
import { Button } from '@/shared/ui/button'
import { AlertCircleIcon, EyeIcon, EyeOffIcon } from '@/shared/ui/icons/icons'

const ERROR_ID = 'login-error'

interface LoginFormProps {
  errorMessage?: string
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

export function LoginForm({ errorMessage }: LoginFormProps) {
  const [passwordVisible, setPasswordVisible] = useState(false)
  const hasError = Boolean(errorMessage)

  const fieldClass = clsx(
    'min-h-11 w-full border bg-bg px-3 text-[14px] text-ink',
    hasError ? 'border-accent' : 'border-field',
  )
  const fieldA11y = {
    'aria-invalid': hasError,
    'aria-describedby': hasError ? ERROR_ID : undefined,
  }

  // No auth API yet: the form is not submitted anywhere
  const handleSubmit = (event: SubmitEvent<HTMLFormElement>) => {
    event.preventDefault()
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
              name="username"
              autoComplete="username"
              placeholder="Например, a.kim"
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

          <label
            htmlFor="login-remember"
            className="flex min-h-11 cursor-pointer items-center gap-2.5 text-[14px] text-ink-soft"
          >
            <input
              id="login-remember"
              type="checkbox"
              name="remember"
              className="m-0 size-[18px] flex-none accent-accent"
            />
            <span>Запомнить это устройство</span>
          </label>
        </div>

        <div className="flex flex-col gap-4">
          <Button type="submit" size="lg" className="w-full">
            Войти
          </Button>
          <p className="text-[13px] leading-[1.55] text-secondary">
            Забыли пароль или нет доступа? Обратитесь к администратору системы.
          </p>
        </div>
      </form>
    </div>
  )
}
