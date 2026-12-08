// frontend/src/modules/portfolio/internal/useBacktestStudy.js
// NEW FILE (Phase 9.3c)
//
// Loads the saved robustness study once (a static report, the same for every user).

import apiClient from '../../../lib/apiClient';
import { useApiData } from './useApiData';

export function useBacktestStudy() {
  return useApiData(
    'backtest-study',
    () => apiClient.get('/api/ai-gateway/backtest/study'),
    'Failed to load the robustness study.'
  );
}
