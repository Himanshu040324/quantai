// frontend/src/modules/auth/LoginPage.jsx
// REPLACING EXISTING FILE (Phase 8: shared layout, labelled fields, show/hide password)

import { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { Button, ErrorBanner, inputClass } from '../../lib/ui';
import AuthLayout from './AuthLayout';
import PasswordField from './PasswordField';
import { useAuth } from './authContext';

export default function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [errors, setErrors] = useState([]);
  const [isSubmitting, setIsSubmitting] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setErrors([]);
    setIsSubmitting(true);

    try {
      await login(email, password);
      navigate('/dashboard');
    } catch (err) {
      const apiErrors = err.response?.data?.errors;
      setErrors(apiErrors?.length ? apiErrors : ['Something went wrong. Please try again.']);
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <AuthLayout
      title="Welcome back"
      subtitle="Log in to view your portfolio."
      footer={
        <>
          Don&apos;t have an account?{' '}
          <Link to="/signup" className="text-secondary hover:underline">
            Sign up
          </Link>
        </>
      }
    >
      {errors.length > 0 && <ErrorBanner className="mb-4" message={errors.join(' ')} />}

      <form onSubmit={handleSubmit} className="space-y-4" noValidate={false}>
        <div>
          <label className="block text-sm font-medium text-text-main" htmlFor="email">
            Email
          </label>
          <input
            id="email"
            type="email"
            required
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className={inputClass}
          />
        </div>

        <PasswordField
          id="password"
          value={password}
          autoComplete="current-password"
          onChange={(e) => setPassword(e.target.value)}
        />

        <Button type="submit" loading={isSubmitting} loadingLabel="Logging in..." className="w-full py-2.5">
          Log in
        </Button>
      </form>
    </AuthLayout>
  );
}
