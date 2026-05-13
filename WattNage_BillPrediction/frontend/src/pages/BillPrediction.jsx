/**
 * BillPrediction_Enhanced.jsx
 * WattNage — Electricity Bill Prediction Dashboard
 * Enhanced React Component with rich visualisations
 * Drop-in replacement for BillPrediction.jsx
 *
 * Changes from original:
 *  - Composite chart: actual + forecast area + confidence band + running-total bar
 *  - Dual-axis daily breakdown (kWh left, cumulative bill right)
 *  - Animated KPI counters on data load
 *  - Bill gauge (arc) showing tier position
 *  - Collapsible 30-day table with sortable columns
 *  - Dark-mode-only palette (matches original app shell)
 */

import React, { useState, useMemo, useEffect, useRef } from 'react';
import {
  ComposedChart, AreaChart, Area, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ReferenceLine, ResponsiveContainer, Line, Legend,
} from 'recharts';
import {
  Zap, TrendingUp, AlertCircle, CheckCircle, Clock, Cpu,
  RefreshCw, Play, Calendar, ChevronRight, BarChart2,
  TableProperties, ArrowUpDown, Info,
} from 'lucide-react';
import { useBillPrediction } from '../hooks/useBillPrediction';

// ─── Tier Configuration ─────────────────────────────────────────────────────
const TIERS = {
  'Tier-A': { color: '#10b981', bg: 'bg-emerald-500/10', border: 'border-emerald-500/30', text: 'text-emerald-400', label: 'Tier A · Low Usage',   range: 'Rs 0 – 1,000',   deg: 0   },
  'Tier-B': { color: '#f59e0b', bg: 'bg-amber-500/10',   border: 'border-amber-500/30',   text: 'text-amber-400',   label: 'Tier B · Moderate',   range: 'Rs 1,000 – 3,000', deg: 90  },
  'Tier-C': { color: '#f97316', bg: 'bg-orange-500/10',  border: 'border-orange-500/30',  text: 'text-orange-400',  label: 'Tier C · High Usage', range: 'Rs 3,000 – 6,000', deg: 180 },
  'Tier-D': { color: '#ef4444', bg: 'bg-red-500/10',     border: 'border-red-500/30',     text: 'text-red-400',     label: 'Tier D · Very High',  range: 'Rs 6,000+',        deg: 260 },
};
function getTierCfg(tier) {
  const key = Object.keys(TIERS).find(k => tier?.startsWith(k));
  return TIERS[key] ?? TIERS['Tier-B'];
}

// ─── Animated Counter ────────────────────────────────────────────────────────
function useCounter(target, duration = 900) {
  const [val, setVal] = useState(0);
  const frame = useRef(null);
  useEffect(() => {
    if (target == null) return;
    const start = Date.now();
    const tick = () => {
      const pct = Math.min((Date.now() - start) / duration, 1);
      const ease = 1 - Math.pow(1 - pct, 3);
      setVal(Math.round(target * ease));
      if (pct < 1) frame.current = requestAnimationFrame(tick);
    };
    frame.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame.current);
  }, [target, duration]);
  return val;
}

// ─── Bill Arc Gauge ──────────────────────────────────────────────────────────
function BillGauge({ bill, tier }) {
  const cfg = getTierCfg(tier);
  const max = tier?.startsWith('Tier-D') ? Math.max(bill * 1.25, 8000) : 6000;
  const pct = Math.min(bill / max, 1);
  const angle = -220 + pct * 260; // arc from -220° to +40°
  const r = 64, cx = 80, cy = 80;
  const toRad = (d) => (d * Math.PI) / 180;
  const arcPath = (start, end, r) => {
    const s = toRad(start), e = toRad(end);
    const large = end - start > 180 ? 1 : 0;
    return `M ${cx + r * Math.cos(s)} ${cy + r * Math.sin(s)} A ${r} ${r} 0 ${large} 1 ${cx + r * Math.cos(e)} ${cy + r * Math.sin(e)}`;
  };
  return (
    <svg width="160" height="110" viewBox="0 0 160 110" className="mx-auto">
      {/* Track */}
      <path d={arcPath(-220, 40, r)} fill="none" stroke="#1e293b" strokeWidth="10" strokeLinecap="round" />
      {/* Tier segments */}
      {[
        { start: -220, end: -155, color: '#10b981' },
        { start: -155, end: -90,  color: '#f59e0b' },
        { start: -90,  end: -25,  color: '#f97316' },
        { start: -25,  end: 40,   color: '#ef4444' },
      ].map((seg, i) => (
        <path key={i} d={arcPath(seg.start, seg.end, r)} fill="none" stroke={seg.color}
              strokeWidth="3" strokeLinecap="butt" opacity="0.3" />
      ))}
      {/* Value arc */}
      <path d={arcPath(-220, -220 + pct * 260, r)} fill="none" stroke={cfg.color}
            strokeWidth="8" strokeLinecap="round" />
      {/* Needle */}
      <line
        x1={cx} y1={cy}
        x2={cx + (r - 4) * Math.cos(toRad(angle))}
        y2={cy + (r - 4) * Math.sin(toRad(angle))}
        stroke={cfg.color} strokeWidth="2.5" strokeLinecap="round"
      />
      <circle cx={cx} cy={cy} r="4" fill={cfg.color} />
      <text x={cx} y={cy + 22} textAnchor="middle" fill="#94a3b8" fontSize="9">Rs {bill?.toLocaleString()}</text>
    </svg>
  );
}

// ─── Custom Tooltip ──────────────────────────────────────────────────────────
function DarkTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 shadow-2xl text-xs">
      <p className="text-slate-300 font-semibold mb-2">Day {label}</p>
      {payload.map((p, i) => p.value != null && (
        <div key={i} className="flex items-center gap-2 mb-1">
          <div className="w-2 h-2 rounded-full flex-shrink-0" style={{ background: p.color || p.stroke }} />
          <span className="text-slate-400">{p.name}:</span>
          <span className="text-white font-bold">
            {p.name?.includes('Bill') ? `Rs ${p.value.toLocaleString()}` : `${Number(p.value).toFixed(3)} kWh`}
          </span>
        </div>
      ))}
    </div>
  );
}

// ─── KPI Card ────────────────────────────────────────────────────────────────
function KpiCard({ label, value, sub, accentColor, icon: Icon, tier, animVal }) {
  return (
    <div className="bg-slate-800/60 border border-slate-700/50 rounded-2xl p-5 flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">{label}</span>
        {Icon && <Icon size={14} color={accentColor || '#64748b'} />}
      </div>
      <div className="text-xl font-black text-white leading-tight">
        {animVal != null ? `Rs ${animVal.toLocaleString()}` : (value ?? '—')}
      </div>
      {tier && <TierBadge tier={tier} />}
      {sub && !tier && <div className="text-xs text-slate-500">{sub}</div>}
    </div>
  );
}

function TierBadge({ tier }) {
  const cfg = getTierCfg(tier);
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-bold border ${cfg.bg} ${cfg.border} ${cfg.text}`}>
      <span className="w-1.5 h-1.5 rounded-full" style={{ background: cfg.color }} />
      {cfg.label}
    </span>
  );
}

// ─── Sort helper ─────────────────────────────────────────────────────────────
function useSortedTable(rows) {
  const [sort, setSort] = useState({ key: 'day', dir: 1 });
  const sorted = useMemo(() => [...rows].sort((a, b) => {
    const av = a[sort.key], bv = b[sort.key];
    return typeof av === 'number' ? (av - bv) * sort.dir : String(av).localeCompare(String(bv)) * sort.dir;
  }), [rows, sort]);
  const toggle = (key) => setSort(s => ({ key, dir: s.key === key ? -s.dir : 1 }));
  return { sorted, sort, toggle };
}

// ─── Main Component ──────────────────────────────────────────────────────────
export default function BillPrediction() {
  const {
    data, isRunning, pipelineStatus,
    error, hasDevice, lastFetchedAt,
    clearError, triggerAndFetch,
  } = useBillPrediction();

  const [activeTab, setActiveTab] = useState('chart');
  const [showDualAxis, setShowDualAxis] = useState(false);

  const mb   = data?.final_monthly_bill;
  const a14  = data?.actual_D1_14;
  const f16  = data?.forecast_D15_30;
  const bc   = data?.billing_cycle;
  const ud   = data?.userDetails;
  const tierCfg = getTierCfg(mb?.tier);

  // Animated bill counter
  const animBill = useCounter(mb?.bill_LKR ?? 0, 1200);

  // Build chart data
  const chartData = useMemo(() => {
    if (!data) return [];
    const actual = (a14?.daily_breakdown || []).map(r => ({
      day: r.day, date: r.date,
      actual: r.kwh,
      cumBill: r.cumulative_bill_LKR,
    }));
    const forecast = (f16?.daily_breakdown || []).map(r => ({
      day: r.day, date: r.date,
      forecast: r.kwh,
      lower: r.lower_kwh,
      upper: r.upper_kwh,
      cumBill: r.cumulative_bill_LKR,
    }));
    return [...actual, ...forecast];
  }, [data]);

  // Build table rows
  const tableRows = useMemo(() => [
    ...(a14?.daily_breakdown || []).map(r => ({ ...r, type: 'actual',   is_weekend: false })),
    ...(f16?.daily_breakdown || []).map(r => ({ ...r, type: 'forecast' })),
  ], [data]);

  const { sorted, sort, toggle } = useSortedTable(tableRows);

  if (!hasDevice) {
    return (
      <PageShell>
        <EmptyState icon="📡" title="No device linked"
          body="Your account doesn't have an IoT device linked yet. A staff member will connect your device during installation." />
      </PageShell>
    );
  }

  const hasResults = !!data;

  return (
    <PageShell>
      {/* Header */}
      <div className="flex items-start justify-between mb-6 flex-wrap gap-3">
        <div>
          <h1 className="text-xl font-black text-white tracking-tight">Bill Prediction</h1>
          <p className="text-xs text-slate-500 mt-0.5">AI-powered monthly bill forecast · XGBoost v9 + LightGBM ensemble</p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          {lastFetchedAt && !isRunning && (
            <div className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-800 border border-slate-700 rounded-full text-[10px] text-slate-400">
              <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
              Updated {lastFetchedAt.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </div>
          )}
          {hasResults && !isRunning && (
            <button onClick={triggerAndFetch}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-full text-[10px] text-slate-400 hover:text-white transition-colors">
              <RefreshCw size={11} /> Re-run
            </button>
          )}
        </div>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="flex items-start gap-3 px-4 py-3 mb-5 bg-red-950/40 border border-red-700/40 rounded-xl text-sm text-red-400">
          <AlertCircle size={15} className="flex-shrink-0 mt-0.5" />
          <span className="flex-1 leading-relaxed">{error}</span>
          <button onClick={clearError} className="flex-shrink-0 hover:text-red-300 text-lg leading-none">×</button>
        </div>
      )}

      {isRunning && <RunningState />}
      {!isRunning && !hasResults && !error && <ReadyState onTrigger={triggerAndFetch} />}

      {!isRunning && hasResults && (
        <>
          {/* Billing Cycle Strip */}
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 px-5 py-3 mb-5 bg-slate-800/50 border border-slate-700/50 rounded-xl text-xs">
            <InfoPill icon={<Cpu size={11} className="text-slate-500" />}    label="Device"        value={ud?.deviceId ?? data?.deviceId ?? '—'} mono />
            <Sep />
            <InfoPill icon={<Calendar size={11} className="text-slate-500" />} label="Billing Cycle" value={bc ? `${bc.start} → ${bc.end}` : '—'} />
            <Sep />
            <InfoPill icon={<Clock size={11} className="text-slate-500" />}  label="Last Billed"   value={bc?.lastBilledDate ?? ud?.lastBilledDate ?? '—'} />
            <Sep />
            <InfoPill label="Source" value={bc?.source ?? 'Staff panel'} />
          </div>

          {/* KPI + Gauge Row */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 mb-5 items-start">
            {/* Gauge card */}
            <div className={`lg:col-span-1 bg-slate-800/60 border ${tierCfg.border} rounded-2xl p-4 flex flex-col items-center gap-1`}>
              <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest self-start">Bill Gauge</span>
              <BillGauge bill={mb?.bill_LKR} tier={mb?.tier} />
              <TierBadge tier={mb?.tier} />
            </div>

            {/* KPI Cards */}
            <KpiCard label="Predicted Monthly Bill"      animVal={animBill}       tier={mb?.tier}  accentColor={tierCfg.color} icon={Zap}         />
            <KpiCard label="Actual kWh (Days 1–14)"      value={a14?.total_kwh != null ? `${a14.total_kwh} kWh` : '—'}   sub={a14?.avg_daily_kwh != null ? `Avg ${a14.avg_daily_kwh} kWh / day` : null} accentColor="#3b82f6" icon={CheckCircle} />
            <KpiCard label="Forecast kWh (Days 15–30)"   value={f16?.total_kwh != null ? `${f16.total_kwh} kWh` : '—'}   sub={f16?.days != null ? `${f16.days} days predicted` : null}              accentColor="#f59e0b" icon={TrendingUp}  />
            <KpiCard label="80% Confidence Range"        value={mb?.bill_lower_LKR != null ? `Rs ${mb.bill_lower_LKR.toLocaleString()}` : '—'} sub={mb?.bill_upper_LKR != null ? `→ Rs ${mb.bill_upper_LKR.toLocaleString()}` : null} accentColor="#8b5cf6" icon={AlertCircle}  />
          </div>

          {/* Chart Card */}
          <div className="bg-slate-800/50 border border-slate-700/50 rounded-2xl p-5 mb-4">
            <div className="flex items-center justify-between mb-2 flex-wrap gap-2">
              <div>
                <h2 className="text-sm font-bold text-white">Daily Load Forecast</h2>
                <p className="text-[10px] text-slate-500 mt-0.5">
                  Actual Days 1–14 · XGBoost v9 Forecast Days 15–30 · 80% confidence band
                </p>
              </div>
              <div className="flex items-center gap-2">
                {/* Dual axis toggle */}
                <button onClick={() => setShowDualAxis(v => !v)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors
                    ${showDualAxis ? 'bg-indigo-600/30 text-indigo-300 border border-indigo-500/30' : 'bg-slate-900/60 text-slate-500 border border-slate-700/50 hover:text-slate-300'}`}>
                  <TrendingUp size={11} /> {showDualAxis ? 'Hide cumul. bill' : 'Show cumul. bill'}
                </button>
                {/* Tab switcher */}
                <div className="flex gap-1 bg-slate-900/60 rounded-lg p-1">
                  {[['chart', <BarChart2 size={12} />, 'Chart'], ['table', <TableProperties size={12} />, 'Table']].map(([val, icon, lbl]) => (
                    <button key={val} onClick={() => setActiveTab(val)}
                      className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors
                        ${activeTab === val ? 'bg-slate-700 text-white shadow' : 'text-slate-500 hover:text-slate-300'}`}>
                      {icon}{lbl}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {activeTab === 'chart' && (
              <>
                {/* Legend */}
                <div className="flex flex-wrap gap-4 mb-4 text-[10px] text-slate-500">
                  <LegendItem color="#3b82f6" label="Actual kWh (D1–14)" />
                  <LegendItem color="#f59e0b" label="Forecast kWh (D15–30)" dashed />
                  <LegendItem color="#14b8a6" label="80% Confidence Band" area />
                  {showDualAxis && <LegendItem color="#a78bfa" label="Cumul. Bill (Rs)" line />}
                </div>

                <ResponsiveContainer width="100%" height={300}>
                  <ComposedChart data={chartData} margin={{ top: 4, right: showDualAxis ? 60 : 4, left: -10, bottom: 20 }}>
                    <defs>
                      <linearGradient id="gAct" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%"  stopColor="#3b82f6" stopOpacity={0.3} />
                        <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                      </linearGradient>
                      <linearGradient id="gFor" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%"  stopColor="#f59e0b" stopOpacity={0.25} />
                        <stop offset="95%" stopColor="#f59e0b" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="day" stroke="#334155" tick={{ fontSize: 10, fill: '#475569' }} tickLine={false}
                      label={{ value: 'Billing Day', position: 'insideBottom', offset: -14, style: { fill: '#475569', fontSize: 10 } }} />
                    <YAxis yAxisId="kwh" stroke="#334155" tick={{ fontSize: 10, fill: '#475569' }} tickLine={false} axisLine={false}
                      label={{ value: 'kWh', angle: -90, position: 'insideLeft', offset: 12, style: { fill: '#475569', fontSize: 10 } }} />
                    {showDualAxis && (
                      <YAxis yAxisId="bill" orientation="right" stroke="#334155"
                        tick={{ fontSize: 10, fill: '#475569' }} tickLine={false} axisLine={false}
                        tickFormatter={v => `Rs${(v/1000).toFixed(0)}k`} />
                    )}
                    <Tooltip content={<DarkTooltip />} />
                    <ReferenceLine yAxisId="kwh" x={14.5} stroke="#334155" strokeDasharray="4 2"
                      label={{ value: '← Actual | Forecast →', position: 'top', style: { fill: '#475569', fontSize: 9 } }} />

                    {/* Confidence band */}
                    <Area yAxisId="kwh" type="monotone" dataKey="upper" stroke="none" fill="#14b8a6" fillOpacity={0.15} legendType="none" connectNulls />
                    <Area yAxisId="kwh" type="monotone" dataKey="lower" stroke="none" fill="#0f172a" fillOpacity={1}    legendType="none" connectNulls />

                    {/* Actual kWh */}
                    <Area yAxisId="kwh" type="monotone" dataKey="actual" stroke="#3b82f6" strokeWidth={2.5}
                      fill="url(#gAct)" dot={{ r: 3, fill: '#3b82f6', strokeWidth: 0 }} activeDot={{ r: 5 }} name="Actual kWh" connectNulls />

                    {/* Forecast kWh */}
                    <Area yAxisId="kwh" type="monotone" dataKey="forecast" stroke="#f59e0b" strokeWidth={2.5}
                      strokeDasharray="5 3" fill="url(#gFor)" dot={{ r: 3, fill: '#f59e0b', strokeWidth: 0 }} activeDot={{ r: 5 }} name="Forecast kWh" connectNulls />

                    {/* Cumulative bill overlay */}
                    {showDualAxis && (
                      <Line yAxisId="bill" type="monotone" dataKey="cumBill" stroke="#a78bfa" strokeWidth={1.5}
                        dot={false} name="Cumul. Bill (Rs)" strokeDasharray="3 2" connectNulls />
                    )}
                  </ComposedChart>
                </ResponsiveContainer>
              </>
            )}

            {activeTab === 'table' && (
              <div className="overflow-x-auto rounded-xl">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-700">
                      {[
                        ['day',                    'Day'],
                        ['date',                   'Date'],
                        ['kwh',                    'kWh'],
                        ['lower_kwh',              'Low'],
                        ['upper_kwh',              'High'],
                        ['daily_bill_LKR',         'Day Bill (Rs)'],
                        ['cumulative_bill_LKR',    'Cumul. (Rs)'],
                        ['type',                   'Type'],
                      ].map(([key, lbl]) => (
                        <th key={key} onClick={() => toggle(key)}
                          className="px-3 py-2.5 text-right text-[10px] font-semibold text-slate-500 uppercase tracking-wide whitespace-nowrap first:text-left cursor-pointer hover:text-slate-300 select-none">
                          <span className="flex items-center gap-1 justify-end first:justify-start">
                            {lbl} <ArrowUpDown size={9} className={sort.key === key ? 'text-indigo-400' : 'opacity-30'} />
                          </span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {sorted.map((r, i) => (
                      <tr key={i} className="hover:bg-slate-800/40 transition-colors">
                        <td className="px-3 py-2 font-bold text-white">{r.day}</td>
                        <td className="px-3 py-2 text-right text-slate-500 font-mono text-[10px]">{r.date}</td>
                        <td className="px-3 py-2 text-right font-semibold text-white">{r.kwh}</td>
                        <td className="px-3 py-2 text-right text-slate-600">{r.lower_kwh ?? '—'}</td>
                        <td className="px-3 py-2 text-right text-slate-600">{r.upper_kwh ?? '—'}</td>
                        <td className="px-3 py-2 text-right text-slate-300">{r.daily_bill_LKR?.toLocaleString()}</td>
                        <td className="px-3 py-2 text-right text-slate-300">{r.cumulative_bill_LKR?.toLocaleString()}</td>
                        <td className="px-3 py-2 text-right">
                          <span className={`inline-flex px-2 py-0.5 rounded-full text-[9px] font-bold
                            ${r.type === 'actual'
                              ? 'bg-blue-500/10 text-blue-400 border border-blue-500/20'
                              : r.is_weekend
                                ? 'bg-purple-500/10 text-purple-400 border border-purple-500/20'
                                : 'bg-amber-500/10 text-amber-400 border border-amber-500/20'}`}>
                            {r.type === 'actual' ? 'Actual' : r.is_weekend ? 'Forecast [WE]' : 'Forecast'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Bill Summary */}
          <div className="bg-slate-800/50 border border-slate-700/50 rounded-2xl p-5">
            <div className="flex items-start justify-between mb-5 flex-wrap gap-3">
              <div>
                <h2 className="text-sm font-bold text-white">Bill Summary</h2>
                <p className="text-[10px] text-slate-500 mt-0.5">Sri Lankan CEB tiered tariff · XGBoost v9 + LightGBM ensemble</p>
              </div>
              <TierBadge tier={mb?.tier} />
            </div>

            <div className="flex items-baseline gap-2 mb-5">
              <span className="text-5xl font-black tracking-tighter" style={{ color: tierCfg.color }}>
                Rs {animBill.toLocaleString()}
              </span>
              <span className="text-2xl text-slate-600 font-light">/=</span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mb-5">
              {[
                { label: 'Actual (D1–14)',    value: `Rs ${a14?.total_bill_LKR?.toLocaleString()}`,  sub: `${a14?.total_kwh} kWh`, color: '#3b82f6' },
                { label: 'Forecast (D15–30)', value: `Rs ${f16?.total_bill_LKR?.toLocaleString()}`,  sub: `${f16?.total_kwh} kWh`, color: '#f59e0b' },
                { label: '80% Range',         value: `Rs ${mb?.bill_lower_LKR?.toLocaleString()} – ${mb?.bill_upper_LKR?.toLocaleString()}`, sub: 'Confidence interval', color: '#8b5cf6' },
              ].map(({ label, value, sub, color }) => (
                <div key={label} className="bg-slate-900/50 rounded-xl px-4 py-3 border border-slate-700/40">
                  <div className="text-[9px] text-slate-500 font-bold uppercase tracking-widest mb-1">{label}</div>
                  <div className="text-sm font-bold" style={{ color }}>{value}</div>
                  <div className="text-[10px] text-slate-600 mt-0.5">{sub}</div>
                </div>
              ))}
            </div>

            {mb?.tier_margin && (
              <div className={`flex items-center gap-2 px-4 py-2.5 rounded-xl border mb-4 text-xs ${tierCfg.bg} ${tierCfg.border}`}>
                <ChevronRight size={12} className={tierCfg.text} />
                <span className={tierCfg.text}>{mb.tier_margin}</span>
              </div>
            )}

            {mb?.formula && (
              <div className="px-4 py-2.5 bg-slate-900/60 border border-slate-700/40 rounded-xl font-mono text-[10px] text-slate-500 mb-4">
                📐 {mb.formula}
              </div>
            )}

            <div className="flex items-center gap-3 pt-4 border-t border-slate-700/50 text-[10px] text-slate-600 flex-wrap">
              <span className="flex items-center gap-1">
                <Cpu size={10} /> Device: <span className="font-mono text-slate-500 ml-1">{ud?.deviceId ?? data?.deviceId}</span>
              </span>
              <span>·</span>
              <span className="flex items-center gap-1">
                <Clock size={10} /> Last billed: <span className="text-slate-500 ml-1">{bc?.lastBilledDate ?? ud?.lastBilledDate ?? '—'}</span>
              </span>
              <span className="ml-auto font-mono">XGBoost v9 + LightGBM · FastAPI</span>
            </div>
          </div>
        </>
      )}
    </PageShell>
  );
}

// ─── Utility Sub-components ──────────────────────────────────────────────────
function PageShell({ children }) {
  return (
    <div className="min-h-screen bg-slate-900 text-white overflow-y-auto">
      <div className="max-w-5xl mx-auto px-6 py-8">{children}</div>
    </div>
  );
}

function EmptyState({ icon, title, body }) {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center gap-4 px-8">
      <span className="text-5xl">{icon}</span>
      <p className="text-base font-semibold text-slate-300">{title}</p>
      <p className="text-sm text-slate-500 leading-relaxed max-w-sm">{body}</p>
    </div>
  );
}

function ReadyState({ onTrigger }) {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center gap-6 px-8">
      <div className="relative">
        <div className="w-20 h-20 rounded-full bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center">
          <Zap size={32} className="text-indigo-400" />
        </div>
        <div className="absolute inset-0 rounded-full bg-indigo-500/5 animate-ping" />
      </div>
      <div>
        <h2 className="text-lg font-black text-white mb-2">Ready to Predict Your Bill</h2>
        <p className="text-sm text-slate-400 leading-relaxed max-w-sm">
          Click below to run the AI model on your device's consumption data.
          The model uses your first 14 days of readings to forecast the full billing cycle.
        </p>
      </div>
      <div className="w-full max-w-sm bg-slate-800/50 border border-slate-700/50 rounded-2xl p-5 text-left space-y-3">
        <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">What happens</p>
        {[
          ['📊', 'Your 5-second sensor readings are aggregated into daily features'],
          ['🤖', 'XGBoost + LightGBM ensemble trains on your usage history'],
          ['📈', 'Days 15–30 are forecast and combined with actual Days 1–14'],
          ['💡', 'Your predicted monthly bill is calculated using CEB tariff tiers'],
        ].map(([icon, text]) => (
          <div key={text} className="flex items-start gap-3 text-xs text-slate-400">
            <span className="text-base leading-tight flex-shrink-0">{icon}</span>
            <span className="leading-relaxed">{text}</span>
          </div>
        ))}
      </div>
      <div className="space-y-2 text-center">
        <button onClick={onTrigger}
          className="flex items-center gap-2.5 px-8 py-3.5 bg-indigo-600 hover:bg-indigo-500 active:bg-indigo-700 text-white font-bold rounded-2xl text-sm transition-all duration-150 shadow-lg shadow-indigo-900/40">
          <Play size={15} /> Run Bill Prediction
        </button>
        <p className="text-[10px] text-slate-600">Takes 1–3 minutes</p>
      </div>
    </div>
  );
}

function RunningState() {
  const steps = [
    { label: 'Connecting to sensor database',       done: true  },
    { label: 'Loading your billing cycle',          done: true  },
    { label: 'Building daily feature matrix',       done: true  },
    { label: 'Training XGBoost + LightGBM models', done: false },
    { label: 'Forecasting Days 15–30',              done: false },
    { label: 'Calculating CEB tariff bill',         done: false },
  ];
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center gap-6 px-8">
      <div className="relative w-20 h-20">
        <div className="absolute inset-0 rounded-full border-4 border-slate-700" />
        <div className="absolute inset-0 rounded-full border-4 border-t-indigo-500 border-r-transparent border-b-transparent border-l-transparent animate-spin" />
        <div className="absolute inset-2 rounded-full bg-slate-800/80 flex items-center justify-center">
          <Zap size={22} className="text-indigo-400 animate-pulse" />
        </div>
      </div>
      <div>
        <h2 className="text-lg font-black text-white mb-1">Running Prediction…</h2>
        <p className="text-sm text-slate-500">The AI model is processing your consumption data. This takes 1–3 minutes.</p>
      </div>
      <div className="w-full max-w-sm bg-slate-800/50 border border-slate-700/50 rounded-2xl p-5 text-left space-y-3">
        {steps.map(({ label, done }, i) => (
          <div key={i} className="flex items-center gap-3 text-xs">
            <div className={`w-4 h-4 rounded-full flex-shrink-0 flex items-center justify-center
              ${done ? 'bg-emerald-500/20 border border-emerald-500/40'
                : i === steps.findIndex(s => !s.done) ? 'bg-indigo-500/20 border border-indigo-500/40'
                  : 'bg-slate-700/50 border border-slate-600/30'}`}>
              {done
                ? <CheckCircle size={10} className="text-emerald-400" />
                : i === steps.findIndex(s => !s.done)
                  ? <svg className="animate-spin w-2 h-2 text-indigo-400" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"/>
                    </svg>
                  : <div className="w-1.5 h-1.5 rounded-full bg-slate-600" />}
            </div>
            <span className={done ? 'text-slate-400' : i === steps.findIndex(s => !s.done) ? 'text-white font-medium' : 'text-slate-600'}>
              {label}
            </span>
          </div>
        ))}
      </div>
      <p className="text-[10px] text-slate-600 animate-pulse">Please keep this page open while the model runs…</p>
    </div>
  );
}

function InfoPill({ icon, label, value, mono = false }) {
  return (
    <div className="flex items-center gap-1.5">
      {icon}
      <span className="text-slate-500">{label}</span>
      <span className={`font-semibold text-slate-300 ${mono ? 'font-mono' : ''}`}>{value}</span>
    </div>
  );
}

function Sep() { return <div className="w-px h-3 bg-slate-700 hidden sm:block" />; }

function LegendItem({ color, label, dashed, area, line }) {
  return (
    <div className="flex items-center gap-1.5">
      {area
        ? <div className="w-4 h-2.5 rounded-sm opacity-40" style={{ background: color }} />
        : line
          ? <div className="w-4 h-0.5 rounded-full border-dashed border-t" style={{ borderColor: color }} />
          : <div className="w-4 h-0.5 rounded-full" style={{ background: dashed ? 'none' : color, borderTop: dashed ? `1.5px dashed ${color}` : 'none' }} />
      }
      <span>{label}</span>
    </div>
  );
}
