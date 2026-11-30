import { fmtPct } from "../format";

/**
 * Half-ring gauge for a share (0–1) against a target tick. The fill is the accent; the band around the
 * target where the figure counts as on target is drawn as a lighter step of the track.
 */
export function Gauge({
  value,
  target,
  tolerance = 0.05,
  size = 132,
  label,
  showValue = true,
}: {
  value: number | null;
  target?: number;
  tolerance?: number;
  size?: number;
  label: string;
  showValue?: boolean;
}) {
  const stroke = Math.max(8, size * 0.1);
  const r = size / 2 - stroke / 2 - 2;
  const cx = size / 2;
  const cy = size / 2;
  const h = size / 2 + stroke / 2 + 4;
  // Angle for share t: 180° (left) to 0° (right).
  const pt = (t: number, rr = r) => {
    const a = Math.PI * (1 - Math.min(1, Math.max(0, t)));
    return [cx + rr * Math.cos(a), cy - rr * Math.sin(a)];
  };
  const arc = (t0: number, t1: number) => {
    const [x0, y0] = pt(t0);
    const [x1, y1] = pt(t1);
    // A half-ring never spans more than 180°, so the large-arc flag is always 0. (Setting it for
    // t1 - t0 > 0.5 drew the long way round, through the bottom of the circle.)
    return `M${x0.toFixed(2)},${y0.toFixed(2)} A${r},${r} 0 0 1 ${x1.toFixed(2)},${y1.toFixed(2)}`;
  };
  const v = value ?? 0;
  const tick = target != null ? [pt(target, r - stroke / 2 - 3), pt(target, r + stroke / 2 + 3)] : null;

  return (
    <svg className="gauge" width={size} height={h} viewBox={`0 0 ${size} ${h}`} role="img" aria-label={label}>
      <path d={arc(0, 1)} fill="none" stroke="var(--track)" strokeWidth={stroke} strokeLinecap="round" />
      {target != null && (
        <path d={arc(Math.max(0, target - tolerance), Math.min(1, target + tolerance))} fill="none" stroke="var(--track-2)" strokeWidth={stroke} />
      )}
      {value != null && v > 0 && <path d={arc(0, v)} fill="none" stroke="var(--accent)" strokeWidth={stroke} strokeLinecap="round" />}
      {tick && (
        <line x1={tick[0][0]} y1={tick[0][1]} x2={tick[1][0]} y2={tick[1][1]} stroke="var(--ink)" strokeWidth={2} strokeLinecap="round" />
      )}
      {showValue && (
        <text x={cx} y={cy - 2} textAnchor="middle" className="gauge__value" fill="var(--ink)">
          {value == null ? "—" : fmtPct(value)}
        </text>
      )}
    </svg>
  );
}
