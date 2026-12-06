// frontend/src/lib/ui/Stat.jsx
// NEW FILE (Phase 8)
import Card from './Card';

export default function Stat({ label, value, hint, tone = 'default' }) {
  const tones = {
    default: 'text-text-main',
    accent: 'text-secondary',
    good: 'text-success',
    bad: 'text-error',
  };
  return (
    <Card>
      <p className="text-sm text-text-muted">{label}</p>
      <p className={`mt-1 text-xl font-semibold ${tones[tone]}`}>{value}</p>
      {hint && <p className="mt-0.5 text-xs text-text-muted">{hint}</p>}
    </Card>
  );
}
