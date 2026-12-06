// frontend/src/modules/portfolio/OptimizationPanel.jsx
// NEW FILE
//
// Top-level Phase 3 UI: tab toggle between Markowitz/CVaR, an on-demand
// "Compute" trigger per tab (per Himanshu's call — no auto-fetch on
// mount), loading/error states, and a separate on-demand frontier view.
// Composes AllocationChart + FrontierChart; owns no optimization math
// itself — purely presentational + the two fetch hooks.

import { useState } from 'react';
import { Button, ErrorBanner, Section, SlowHint } from '../../lib/ui';
import AllocationChart from './AllocationChart';
import BlackLittermanDetails from './BlackLittermanDetails';
import FrontierChart from './FrontierChart';
import { useOptimize } from './internal/useOptimize';
import { useFrontier } from './internal/useFrontier';

const STRATEGY_TABS = [
  { key: 'markowitz', label: 'Markowitz', accentClass: 'border-math text-math-text' },
  { key: 'cvar', label: 'CVaR', accentClass: 'border-genai text-genai-text' },
  { key: 'black-litterman', label: 'Black-Litterman', accentClass: 'border-ml text-ml-text' },
];

function TabButton({ tab, active, onClick }) {
  return (
    <button
      role="tab"
      aria-selected={active}
      onClick={onClick}
      className={`whitespace-nowrap rounded-t-md border-b-2 px-4 py-2 text-sm font-medium transition-colors ${
        active
          ? tab.accentClass
          : 'border-transparent text-text-muted hover:text-text-main'
      }`}
    >
      {tab.label}
    </button>
  );
}

export default function OptimizationPanel() {
  const [activeTab, setActiveTab] = useState('markowitz');
  const [showFrontier, setShowFrontier] = useState(false);

  const optimize = useOptimize();
  const frontier = useFrontier();

  const handleCompute = () => {
    optimize.run(activeTab);
  };

  const handleToggleFrontier = () => {
    if (!showFrontier && frontier.status === 'idle') {
      frontier.run();
    }
    setShowFrontier((prev) => !prev);
  };

  // The fetched result belongs to whichever strategy was last requested —
  // if the user switches tabs without re-computing, don't show the
  // previous tab's numbers under the new tab's label.
  const resultMatchesActiveTab = optimize.strategy === activeTab;

  return (
    <Section
      id="allocate"
      title="Portfolio optimization"
      category="math"
      description="Choose a method and compute the allocation for your risk profile. Weights are capped at 25% per asset and always sum to 100%. Black-Litterman also blends in the sentiment signals (ML)."
    >
      <div className="mb-3 flex justify-end">
        <Button variant="secondary" onClick={handleToggleFrontier} className="px-3 py-1.5">
          {showFrontier ? 'Hide' : 'Show'} efficient frontier
        </Button>
      </div>

      <div role="tablist" aria-label="Optimization method" className="flex gap-1 overflow-x-auto border-b border-border">
        {STRATEGY_TABS.map((tab) => (
          <TabButton
            key={tab.key}
            tab={tab}
            active={activeTab === tab.key}
            onClick={() => setActiveTab(tab.key)}
          />
        ))}
      </div>

      <div className="mt-4 space-y-4">
        <Button onClick={handleCompute} loading={optimize.status === 'loading'} loadingLabel="Computing...">
          {`Compute ${STRATEGY_TABS.find((t) => t.key === activeTab).label} allocation`}
        </Button>
        <SlowHint active={optimize.status === 'loading'} />

        {optimize.status === 'error' && <ErrorBanner message={optimize.error} onRetry={handleCompute} />}

        {optimize.status === 'success' && resultMatchesActiveTab && (
          <AllocationChart
            allocations={optimize.data.allocations}
            expectedReturn={optimize.data.expected_return}
            expectedVariance={optimize.data.expected_variance}
          />
        )}

        {optimize.status === 'success' && resultMatchesActiveTab && activeTab === 'cvar' && (
          <p className="text-sm text-text-muted">
            Daily CVaR (95% confidence): {(optimize.data.cvar * 100).toFixed(2)}% average one-day
            loss on the worst 5% of days
          </p>
        )}

        {optimize.status === 'success' && resultMatchesActiveTab && activeTab === 'black-litterman' && (
          <BlackLittermanDetails data={optimize.data} />
        )}

        {showFrontier && (
          <>
            {frontier.status === 'loading' && (
              <p className="text-sm text-text-muted">Computing efficient frontier...</p>
            )}
            {frontier.status === 'error' && <ErrorBanner message={frontier.error} onRetry={frontier.run} />}
            {frontier.status === 'success' && (
              <FrontierChart frontier={frontier.data.frontier} recommended={frontier.data.recommended} />
            )}
          </>
        )}
      </div>
    </Section>
  );
}