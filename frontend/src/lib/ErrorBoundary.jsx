// frontend/src/lib/ErrorBoundary.jsx
// NEW FILE (Phase 7)
//
// Catches render-time errors so one broken panel shows a small message instead of blanking the
// whole page. It does not catch failed network calls: those are handled by each hook's own
// error state. `name` is shown to the user and logged for debugging.

import { Component } from 'react';

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
    this.reset = () => this.setState({ failed: false });
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error, info) {
    console.error(`[${this.props.name ?? 'section'}] render failed`, error, info.componentStack);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div role="alert" className="mt-10 rounded-lg border border-error bg-surface p-4">
        <p className="text-sm text-text-main">
          {this.props.name ?? 'This section'} could not be displayed.
        </p>
        <button
          onClick={this.reset}
          className="mt-2 rounded-md border border-border px-3 py-1 text-xs text-text-muted transition-colors hover:border-secondary hover:text-text-main"
        >
          Try again
        </button>
      </div>
    );
  }
}
