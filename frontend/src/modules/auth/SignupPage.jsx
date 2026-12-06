// frontend/src/modules/auth/SignupPage.jsx
// NEW FILE

import { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { Button, ErrorBanner, Field, inputClass } from '../../lib/ui';
import AuthLayout from './AuthLayout';
import PasswordField from './PasswordField';
import { useAuth } from './authContext';

const RISK_OPTIONS = [
  {
    value: 'conservative',
    label: 'Conservative',
    blurb: 'Penalises ups and downs heavily: steadier, lower-volatility mix.',
  },
  { value: 'moderate', label: 'Moderate', blurb: 'A balance between growth and smoothness.' },
  {
    value: 'aggressive',
    label: 'Aggressive',
    blurb: 'Tolerates bigger swings in exchange for a higher expected return.',
  },
];

// Mirrors the server's rules so people see the problem before submitting; the server still decides.
function validate(form) {
  const errors = {};
  if (form.password && (form.password.length < 8 || !/[A-Za-z]/.test(form.password) || !/\d/.test(form.password))) {
    errors.password = 'Use at least 8 characters, including a letter and a number.';
  }
  const capital = Number(form.capitalDisplay);
  if (form.capitalDisplay !== '' && !(capital > 0)) errors.capital = 'Enter an amount greater than zero.';
  const horizon = Number(form.timeHorizonYears);
  if (form.timeHorizonYears !== '' && !(Number.isInteger(horizon) && horizon >= 1 && horizon <= 50)) {
    errors.horizon = 'Enter a whole number of years from 1 to 50.';
  }
  return errors;
}

export default function SignupPage() {
  const { signup } = useAuth();
  const navigate = useNavigate();

  const [form, setForm] = useState({
    email: '',
    password: '',
    capitalDisplay: '', // user enters major units (e.g. rupees), we convert to paise below
    timeHorizonYears: '',
    riskLabel: 'moderate',
  });
  const [errors, setErrors] = useState([]);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [touched, setTouched] = useState({});
  const fieldErrors = validate(form);
  const touch = (name) => setTouched((t) => ({ ...t, [name]: true }));
  const shown = (name) => (touched[name] ? fieldErrors[name] : undefined);

  function updateField(field, value) {
    setForm((f) => ({ ...f, [field]: value }));
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (Object.keys(fieldErrors).length > 0) {
      setTouched({ password: true, capital: true, horizon: true });
      return;
    }
    setErrors([]);
    setIsSubmitting(true);

    try {
      // Convert user-entered major units to the smallest currency unit
      // (integer) before sending, per the monetary integrity rule —
      // the backend rejects non-integer capital outright.
      const capital = Math.round(parseFloat(form.capitalDisplay) * 100);

      await signup({
        email: form.email,
        password: form.password,
        capital,
        timeHorizonYears: parseInt(form.timeHorizonYears, 10),
        riskLabel: form.riskLabel,
      });
      navigate('/dashboard');
    } catch (err) {
      const apiErrors = err.response?.data?.errors;
      setErrors(apiErrors?.length ? apiErrors : ['Something went wrong. Please try again.']);
    } finally {
      setIsSubmitting(false);
    }
  }

  const selectedRisk = RISK_OPTIONS.find((o) => o.value === form.riskLabel);

  return (
    <AuthLayout
      title="Create your account"
      subtitle="Tell us a bit about your investing goals to get started."
      footer={
        <>
          Already have an account?{' '}
          <Link to="/login" className="text-secondary hover:underline">
            Log in
          </Link>
        </>
      }
    >
      {errors.length > 0 && <ErrorBanner className="mb-4" message={errors.join(' ')} />}

      <form onSubmit={handleSubmit} className="space-y-4">
        <Field label="Email">
          <input
            id="email"
            type="email"
            required
            autoComplete="email"
            value={form.email}
            onChange={(e) => updateField('email', e.target.value)}
            className={inputClass}
          />
        </Field>

        <PasswordField
          id="password"
          autoComplete="new-password"
          value={form.password}
          onChange={(e) => updateField('password', e.target.value)}
          onBlur={() => touch('password')}
          error={shown('password')}
          hint="At least 8 characters, with a letter and a number."
        />

        <div>
          <Field label="Starting capital (INR)">
            <input
              id="capital"
              type="number"
              min="0"
              step="0.01"
              required
              inputMode="decimal"
              value={form.capitalDisplay}
              onChange={(e) => updateField('capitalDisplay', e.target.value)}
              onBlur={() => touch('capital')}
              placeholder="e.g. 50000"
              aria-invalid={shown('capital') ? true : undefined}
              className={`${inputClass} ${shown('capital') ? 'border-error' : ''}`}
            />
          </Field>
          {shown('capital') && <p className="mt-1 text-xs text-error">{shown('capital')}</p>}
        </div>

        <div>
          <Field label="Time horizon (years)">
            <input
              id="horizon"
              type="number"
              min="1"
              max="50"
              step="1"
              required
              inputMode="numeric"
              value={form.timeHorizonYears}
              onChange={(e) => updateField('timeHorizonYears', e.target.value)}
              onBlur={() => touch('horizon')}
              placeholder="e.g. 5"
              aria-invalid={shown('horizon') ? true : undefined}
              className={`${inputClass} ${shown('horizon') ? 'border-error' : ''}`}
            />
          </Field>
          {shown('horizon') && <p className="mt-1 text-xs text-error">{shown('horizon')}</p>}
        </div>

        <fieldset>
          <legend className="mb-1 text-sm text-text-muted">Risk appetite</legend>
          <div className="flex gap-2" role="radiogroup" aria-label="Risk appetite">
            {RISK_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                role="radio"
                aria-checked={form.riskLabel === opt.value}
                onClick={() => updateField('riskLabel', opt.value)}
                className={`flex-1 rounded-md border px-2 py-2 text-sm transition-colors ${
                  form.riskLabel === opt.value
                    ? 'border-secondary bg-secondary/20 text-text-main'
                    : 'border-border text-text-muted hover:border-secondary/50'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <p className="mt-2 text-xs text-text-muted">
            {selectedRisk.blurb} All eight assets are stocks, so even &ldquo;aggressive&rdquo; stays an
            equity-only portfolio; this setting changes how much volatility the optimizer accepts, not the
            asset classes.
          </p>
        </fieldset>

        <Button type="submit" loading={isSubmitting} loadingLabel="Creating account..." className="w-full py-2.5">
          Sign up
        </Button>
      </form>
    </AuthLayout>
  );
}
