// frontend/src/modules/portfolio/WhatIfChat.jsx
// NEW FILE (Phase 6)
//
// Conversational what-if assistant (Gen AI-tagged). The model only understands the question
// and words the answer; the numbers come from a fresh Monte Carlo run on the server. Each
// answer can show the facts it was given. Ambiguous questions get a clarifying question.

import { useState } from 'react';
import { CategoryBadge } from '../../lib/ui';
import FactsList from './FactsList';
import { useWhatIfChat } from './internal/useWhatIfChat';

const SUGGESTIONS = ['What if I invest 20,000 a month instead?', 'What if my horizon were 15 years?'];

function Bubble({ message }) {
  const mine = message.role === 'user';
  return (
    <div className={`flex ${mine ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-[85%] rounded-lg px-3 py-2 text-sm ${
          mine
            ? 'bg-primary text-on-accent'
            : message.action === 'error'
              ? 'border border-error bg-error/10 text-error'
              : 'border border-genai bg-surface text-text-main'
        }`}
      >
        <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
        {!mine && message.source === 'template' && (
          <p className="mt-1 text-xs text-warning">
            Shown as the computed facts because the wording could not be verified.
          </p>
        )}
        {!mine && <FactsList facts={message.facts} />}
      </div>
    </div>
  );
}

export default function WhatIfChat({ allocations, monthlyContribution, targetAmount }) {
  const chat = useWhatIfChat();
  const [text, setText] = useState('');

  const submit = (message) => {
    const trimmed = message.trim();
    if (!trimmed || chat.sending) return;
    setText('');
    chat.send(trimmed, { allocations, monthlyContribution, targetAmount });
  };

  return (
    <div className="rounded-lg border border-border bg-surface p-4">
      <div className="mb-1 flex items-center gap-2">
        <h3 className="text-sm font-semibold text-text-main">Ask a what-if</h3>
        <CategoryBadge category="genai" />
      </div>
      <p className="mb-3 text-xs text-text-muted">
        Change your monthly investment, horizon or goal in plain words. The numbers in the reply are
        recomputed by the simulation, not written by the AI.
      </p>

      <div className="mb-3 max-h-96 space-y-3 overflow-y-auto">
        {chat.messages.length === 0 && (
          <div className="flex flex-wrap gap-2">
            {SUGGESTIONS.map((s) => (
              <button
                key={s}
                onClick={() => submit(s)}
                className="rounded-full border border-border px-3 py-1 text-xs text-text-muted transition-colors hover:border-genai hover:text-genai-text"
              >
                {s}
              </button>
            ))}
          </div>
        )}
        {chat.messages.map((m) => (
          <Bubble key={m.id} message={m} />
        ))}
        {chat.sending && <p className="text-xs text-text-muted">Recomputing...</p>}
      </div>

      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          submit(text);
        }}
      >
        <input
          aria-label="Your what-if question"
          className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-text-main"
          maxLength={500}
          value={text}
          placeholder="e.g. What if I invest 20,000 a month instead?"
          onChange={(e) => setText(e.target.value)}
        />
        <button
          type="submit"
          disabled={chat.sending || !text.trim()}
          className="rounded-md bg-genai px-4 py-2 text-sm font-medium text-on-accent transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Send
        </button>
      </form>
    </div>
  );
}
