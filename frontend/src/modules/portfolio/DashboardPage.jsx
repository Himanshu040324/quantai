// frontend/src/modules/portfolio/DashboardPage.jsx
// REPLACING EXISTING FILE (Phase 8: sticky header + section navigation, overview hero)

import { useAuth } from '../auth/authContext';
import ErrorBoundary from '../../lib/ErrorBoundary';
import DashboardHeader from './DashboardHeader';
import OverviewHero from './OverviewHero';
import PriceChart from './PriceChart';
import MlSignalsPanel from './MlSignalsPanel';
import OptimizationPanel from './OptimizationPanel';
import ExplainPanel from './ExplainPanel';
import SimulationPanel from './SimulationPanel';
import BacktestPanel from './BacktestPanel';

export default function DashboardPage() {
  const { user, logout } = useAuth();

  return (
    <div className="page-atmosphere min-h-screen bg-background">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2 focus:text-text-main"
      >
        Skip to content
      </a>
      <DashboardHeader email={user?.email} onLogout={logout} />

      <main id="main" className="mx-auto max-w-6xl px-4 pb-16 sm:px-6">
        <OverviewHero user={user} />
        <ErrorBoundary name="The price chart">
          <PriceChart />
        </ErrorBoundary>
        <ErrorBoundary name="The market signals panel">
          <MlSignalsPanel />
        </ErrorBoundary>
        <ErrorBoundary name="The optimization panel">
          <OptimizationPanel />
        </ErrorBoundary>
        <ErrorBoundary name="The explanation panel">
          <ExplainPanel />
        </ErrorBoundary>
        <ErrorBoundary name="The simulation panel">
          <SimulationPanel />
        </ErrorBoundary>
        <ErrorBoundary name="The backtest panel">
          <BacktestPanel />
        </ErrorBoundary>
        <p className="mt-12 text-center text-xs text-text-muted">
          QuantAI is an educational project. Forecasts and simulations are not guarantees and nothing here is
          financial advice.
        </p>
      </main>
    </div>
  );
}
