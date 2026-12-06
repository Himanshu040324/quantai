// frontend/src/modules/auth/AuthLayout.jsx
// NEW FILE (Phase 8) - the shared frame for the login and signup pages.

import ThemeToggle from '../../lib/theme/ThemeToggle';

export default function AuthLayout({ title, subtitle, children, footer }) {
  return (
    <div className="flex min-h-screen flex-col bg-background px-4 py-6">
      <div className="mx-auto flex w-full max-w-md items-center justify-between">
        <span className="text-lg font-bold tracking-tight text-text-main">
          Quant<span className="text-secondary">AI</span>
        </span>
        <ThemeToggle />
      </div>
      <main className="mx-auto flex w-full max-w-md flex-1 items-center py-6">
        <div className="w-full rounded-lg border border-border bg-surface p-6 sm:p-8">
          <h1 className="mb-1 text-2xl font-semibold text-text-main">{title}</h1>
          <p className="mb-6 text-sm text-text-muted">{subtitle}</p>
          {children}
          <div className="mt-4 text-center text-sm text-text-muted">{footer}</div>
        </div>
      </main>
      <p className="mx-auto max-w-md pb-2 text-center text-xs text-text-muted">
        Educational project. Nothing here is financial advice.
      </p>
    </div>
  );
}
