// frontend/src/lib/ui/Logo.jsx - the brand mark: gradient tile + wordmark.
export default function Logo({ className = '' }) {
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <span aria-hidden="true" className="grid h-8 w-8 place-items-center rounded-xl bg-brand-gradient shadow-lg shadow-primary/30">
        <svg viewBox="0 0 24 24" className="h-4.5 w-4.5" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
          <path d="M5 16l4.5-5 3.5 3.5L19 7" className="text-on-accent" />
        </svg>
      </span>
      <span className="font-display text-lg font-semibold tracking-tight text-text-main">
        Quant<span className="text-brand-gradient">AI</span>
      </span>
    </span>
  );
}
