// frontend/src/App.jsx
// REPLACING EXISTING FILE

import { lazy, Suspense } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider } from './modules/auth/AuthContext.jsx';
import ProtectedRoute from './modules/auth/ProtectedRoute';
import LoginPage from './modules/auth/LoginPage';
import SignupPage from './modules/auth/SignupPage';
import ErrorBoundary from './lib/ErrorBoundary';

// The dashboard pulls in the chart library; load it only once the user is signed in.
const DashboardPage = lazy(() => import('./modules/portfolio/DashboardPage'));
const MethodologyPage = lazy(() => import('./modules/portfolio/MethodologyPage'));

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/signup" element={<SignupPage />} />
          <Route
            path="/dashboard"
            element={
              <ProtectedRoute>
                <ErrorBoundary name="The dashboard">
                  <Suspense
                    fallback={<p className="p-8 text-sm text-text-muted">Loading your dashboard...</p>}
                  >
                    <DashboardPage />
                  </Suspense>
                </ErrorBoundary>
              </ProtectedRoute>
            }
          />
          <Route
            path="/methodology"
            element={
              <ProtectedRoute>
                <ErrorBoundary name="The methodology page">
                  <Suspense fallback={<p className="p-8 text-sm text-text-muted">Loading...</p>}>
                    <MethodologyPage />
                  </Suspense>
                </ErrorBoundary>
              </ProtectedRoute>
            }
          />
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  );
}

