// frontend/src/modules/auth/PasswordField.jsx
// NEW FILE (Phase 8) - password input with a show/hide toggle and an optional error line.

import { useState } from 'react';
import { inputClass } from '../../lib/ui';

export default function PasswordField({ id, value, onChange, onBlur, error, hint, autoComplete }) {
  const [visible, setVisible] = useState(false);
  const describedBy = error ? `${id}-error` : hint ? `${id}-hint` : undefined;
  return (
    <div>
      <label className="block text-sm font-medium text-text-main" htmlFor={id}>
        Password
      </label>
      <div className="relative">
        <input
          id={id}
          type={visible ? 'text' : 'password'}
          required
          value={value}
          onChange={onChange}
          onBlur={onBlur}
          autoComplete={autoComplete}
          aria-invalid={error ? true : undefined}
          aria-describedby={describedBy}
          className={`${inputClass} pr-16 ${error ? 'border-error' : ''}`}
        />
        <button
          type="button"
          onClick={() => setVisible((v) => !v)}
          aria-label={visible ? 'Hide password' : 'Show password'}
          aria-pressed={visible}
          className="absolute inset-y-0 right-0 mt-1 px-3 text-xs text-text-muted hover:text-text-main"
        >
          {visible ? 'Hide' : 'Show'}
        </button>
      </div>
      {error ? (
        <p id={`${id}-error`} className="mt-1 text-xs text-error">
          {error}
        </p>
      ) : (
        hint && (
          <p id={`${id}-hint`} className="mt-1 text-xs text-text-muted">
            {hint}
          </p>
        )
      )}
    </div>
  );
}
