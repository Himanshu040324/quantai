// frontend/src/modules/portfolio/internal/useWhatIfChat.js
// NEW FILE (Phase 6)
//
// Chat state for the what-if assistant. The server is stateless: each send() passes the
// last few turns so a clarifying question ("how much per month?") can be answered naturally.
// Message ids are a local counter (never Math.random/Date during render).

import { useCallback, useRef, useState } from 'react';
import apiClient from '../../../lib/apiClient';

const HISTORY_TURNS = 6;

export function useWhatIfChat() {
  const [messages, setMessages] = useState([]);
  const [sending, setSending] = useState(false);
  const nextIdRef = useRef(1);
  const messagesRef = useRef([]);

  const append = useCallback((message) => {
    const withId = { id: nextIdRef.current++, ...message };
    messagesRef.current = [...messagesRef.current, withId];
    setMessages(messagesRef.current);
  }, []);

  const send = useCallback(
    async (text, { allocations, monthlyContribution, targetAmount }) => {
      const history = messagesRef.current
        .slice(-HISTORY_TURNS)
        .map(({ role, content }) => ({ role, content }));
      append({ role: 'user', content: text });
      setSending(true);
      try {
        const response = await apiClient.post('/api/ai-gateway/chat/what-if', {
          message: text,
          history,
          allocations,
          monthly_contribution: monthlyContribution,
          target_amount: targetAmount,
        });
        const d = response.data;
        append({
          role: 'assistant',
          content: d.reply,
          action: d.action,
          source: d.source,
          facts: d.facts,
        });
      } catch (err) {
        const detail = err.response?.data?.detail;
        append({
          role: 'assistant',
          content: typeof detail === 'string' ? detail : 'Something went wrong. Please try again.',
          action: 'error',
          source: 'system',
          facts: [],
        });
      } finally {
        setSending(false);
      }
    },
    [append]
  );

  return { messages, sending, send };
}
