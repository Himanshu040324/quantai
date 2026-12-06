// frontend/src/lib/ui/Stat.jsx
import Card from './Card';

export default function Stat({ label, value, hint, tone = 'default' }) {
  const tones = {
    default: 'text-text-main',
    accent: 'text-brand-gradient',
    good: 'text-success',
    bad: 'text-error',
  };
  return (
    <Card>
      <p className="text-xs font-medium uppercase tracking-wider text-text-muted">{label}</p>
      <p className={`mt-2 font-display text-2xl font-semibold ${tones[tone]}`}>{value}</p>
      {hint && <p className="mt-1 text-xs text-text-muted">{hint}</p>}
    </Card>
  );
}
