// frontend/src/modules/portfolio/internal/useEvidence.js
// NEW FILE (Phase 9.6c) - the Methodology and Evidence page's data (static, same for every user).

import apiClient from '../../../lib/apiClient';
import { useApiData } from './useApiData';

export function useEvidence() {
  return useApiData('evidence', () => apiClient.get('/api/ai-gateway/evidence'), 'Failed to load the evidence.');
}
