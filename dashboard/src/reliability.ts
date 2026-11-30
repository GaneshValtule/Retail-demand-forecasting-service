// Turns model metrics into terse, plain-language checks for the "Forecast check" page.
import type { MetricsResponse } from "./api";
import { daysAgo, fmtDay, fmtPct, fmtUnits } from "./format";
import { plural, type Tone } from "./plain";

export interface Check {
  key: string;
  /** green = fine, amber = watch, red = act, neutral = not measured yet */
  tone: Tone;
  label: string;
  text: string;
}

export type Verdict = "Good" | "Fair" | "Poor" | "Not yet rated";

export interface Reliability {
  checks: Check[];
  verdict: Verdict;
  tone: Tone;
  /** One terse line, e.g. "Fit to plan orders with." */
  line: string;
}

export const STATUS_WORD: Record<Tone, string> = { green: "OK", amber: "Watch", red: "Act", neutral: "—" };

const RANGE_TARGET = 0.8;

function driftTone(status: string): Tone {
  const s = status.toLowerCase();
  if (["ok", "stable", "none", "green", "pass", "normal", "low"].includes(s)) return "green";
  if (["critical", "drift", "alert", "high", "red", "major", "fail", "severe"].includes(s)) return "red";
  return "amber";
}

export function assessReliability(m: MetricsResponse | null | undefined): Reliability {
  if (!m) return { checks: [], verdict: "Not yet rated", tone: "neutral", line: "No checks have run yet." };
  const checks: Check[] = [];
  const bt = m.backtest;

  if (bt && bt.wrmsse != null && bt.baseline_wrmsse) {
    const gain = 1 - bt.wrmsse / bt.baseline_wrmsse;
    checks.push({
      key: "accuracy",
      tone: gain >= 0.1 ? "green" : gain >= 0 ? "amber" : "red",
      label: "Accuracy",
      text:
        gain >= 0
          ? `${fmtPct(gain)} more accurate than repeating last week's sales.`
          : `${fmtPct(-gain)} less accurate than repeating last week's sales.`,
    });
  } else {
    checks.push({ key: "accuracy", tone: "neutral", label: "Accuracy", text: "Not tested yet." });
  }

  const err = m.live?.wape_28d ?? bt?.wape ?? null;
  if (err != null) {
    const base = bt?.baseline_wape ?? null;
    checks.push({
      key: "error",
      tone: base == null ? "neutral" : err <= base * 0.9 ? "green" : err <= base ? "amber" : "red",
      label: "Daily error",
      text:
        `One item, one day: typically off by ~${fmtPct(err)}` +
        (base != null ? ` (repeating last week: ${fmtPct(base)}).` : "."),
    });
  }

  const cov = m.live?.coverage_28d ?? bt?.coverage ?? null;
  if (cov != null) {
    const gap = Math.abs(cov - RANGE_TARGET);
    checks.push({
      key: "range",
      tone: gap <= 0.07 ? "green" : gap <= 0.15 ? "amber" : "red",
      label: "Range",
      text: `Actual sales fell inside the forecast range ${fmtPct(cov)} of the time. Target ~80%.`,
    });
  }

  const drift = m.drift ?? [];
  if (drift.length > 0) {
    const tones = drift.map((d) => driftTone(d.status));
    const tone: Tone = tones.includes("red") ? "red" : tones.includes("amber") ? "amber" : "green";
    checks.push({
      key: "data",
      tone,
      label: "Incoming data",
      text:
        tone === "green"
          ? "Recent sales and prices look normal."
          : tone === "amber"
            ? "Sales patterns have moved a little. Forecasts may be slightly off."
            : "Sales patterns have shifted. Treat forecasts with care until the next retrain.",
    });
  }

  const n = (m.anomalies ?? []).length;
  checks.push({
    key: "unusual",
    tone: "green",
    label: "Unusual days",
    text:
      n === 0
        ? "None flagged in the last 30 days."
        : `${fmtUnits(n)} ${plural(n, "day")} flagged in the last 30 days and left out of training.`,
  });

  const risk = m.risk;
  if (risk && risk.pr_auc != null) {
    const base = risk.baseline_pr_auc;
    const better = base == null || risk.pr_auc > base;
    const share =
      risk.pr_auc >= 0.45 && risk.pr_auc <= 0.55 ? "about half" : `about ${fmtPct(risk.pr_auc)}`;
    checks.push({
      key: "stockout",
      tone: better ? "green" : "amber",
      label: "Stockout warnings",
      text:
        `Of the items flagged as likely to run out, ${share} really run out within 7 days` +
        (base != null ? ` (score ${risk.pr_auc.toFixed(2)} vs ${base.toFixed(2)} for a simpler model)` : "") +
        "." +
        (risk.recall_top50 != null
          ? ` Each store's top 50 catch ${fmtPct(risk.recall_top50)} of real run-outs.`
          : ""),
    });
  } else {
    checks.push({ key: "stockout", tone: "neutral", label: "Stockout warnings", text: "Not trained yet." });
  }

  const age = daysAgo(m.trained_at);
  const last = m.promotions?.[0];
  const weekly = !last
    ? "First weekly check still to run."
    : last.promoted
      ? "Last weekly check: replaced with a better version."
      : "Last weekly check: kept, the new version wasn't better.";
  checks.push({
    key: "updated",
    tone: age == null ? "neutral" : age > 14 ? "amber" : "green",
    label: "Last retrain",
    text: m.trained_at ? `${fmtDay(m.trained_at)}. ${weekly}` : `Not trained yet. ${weekly}`,
  });

  const alerts = m.alerts ?? [];
  if (alerts.length > 0) {
    checks.push({
      key: "alerts",
      tone: alerts.some((a) => a.level === "critical") ? "red" : "amber",
      label: "Warnings",
      text: `${alerts.length} system ${plural(alerts.length, "warning")}. Details under technical details.`,
    });
  }

  const scored = checks.filter((c) => ["accuracy", "error", "range", "data", "stockout", "alerts"].includes(c.key) && c.tone !== "neutral");
  if (scored.length === 0) return { checks, verdict: "Not yet rated", tone: "neutral", line: "Not enough history to rate yet." };
  const reds = scored.filter((c) => c.tone === "red").length;
  const ambers = scored.filter((c) => c.tone === "amber").length;
  if (reds > 0) return { checks, verdict: "Poor", tone: "red", line: "Check order quantities by hand until this clears." };
  if (ambers > 0)
    return {
      checks,
      verdict: "Fair",
      tone: "amber",
      line: `Usable for ordering. ${ambers} ${plural(ambers, "point")} to watch.`,
    };
  return { checks, verdict: "Good", tone: "green", line: "Fit to plan orders with." };
}
