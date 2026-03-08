import { useState, useMemo } from "react";

const MODELS_API = [
  { name: "Llama 3.1 8B", input: 0.05, output: 0.08, type: "open", params: 8, active: 8, moe: false, thinking: false, caseFit: "Not viable" },
  { name: "Mistral Small 3 (24B)", input: 0.1, output: 0.3, type: "open", params: 24, active: 24, moe: false, thinking: true, caseFit: "Risky" },
  { name: "Qwen 3 32B", input: 0.1, output: 0.2, type: "open", params: 32, active: 32, moe: false, thinking: true, caseFit: "Risky" },
  { name: "Llama 3.3 70B", input: 0.4, output: 0.4, type: "open", params: 70, active: 70, moe: false, thinking: false, caseFit: "Viable" },
  { name: "Qwen 2.5 72B", input: 0.35, output: 0.4, type: "open", params: 72, active: 72, moe: false, thinking: true, caseFit: "Viable" },
  { name: "Llama 3.1 405B", input: 3.75, output: 6.75, type: "open", params: 405, active: 405, moe: false, thinking: false, caseFit: "Recommended" },
  { name: "DeepSeek-V3 (MoE)", input: 0.27, output: 1.1, type: "open", params: 671, active: 37, moe: true, thinking: true, caseFit: "Recommended" },
  { name: "Qwen 3 235B (MoE)", input: 0.2, output: 1.0, type: "open", params: 235, active: 22, moe: true, thinking: true, caseFit: "Recommended" },
  { name: "Mistral Large 3 (MoE)", input: 0.4, output: 2.0, type: "open", params: 675, active: 37, moe: true, thinking: true, caseFit: "Recommended" },
  { name: "DeepSeek-R1 (MoE)", input: 0.55, output: 2.19, type: "open", params: 671, active: 37, moe: true, thinking: true, caseFit: "Best-in-class" },
  { name: "GPT-4o Mini", input: 0.15, output: 0.6, type: "proprietary", thinking: false, caseFit: "Risky" },
  { name: "Gemini 2.5 Flash", input: 0.15, output: 0.6, type: "proprietary", thinking: true, caseFit: "Viable" },
  { name: "Claude Haiku 4.5", input: 1.0, output: 5.0, type: "proprietary", thinking: true, caseFit: "Viable" },
  { name: "GPT-5", input: 1.25, output: 10.0, type: "proprietary", thinking: true, caseFit: "Recommended" },
  { name: "Gemini 2.5 Pro", input: 1.25, output: 10.0, type: "proprietary", thinking: true, caseFit: "Best-in-class" },
  { name: "Claude Sonnet 4.6", input: 3.0, output: 15.0, type: "proprietary", thinking: true, caseFit: "Recommended" },
  { name: "Claude Opus 4.6", input: 5.0, output: 25.0, type: "proprietary", thinking: true, caseFit: "Best-in-class" },
];

const GPUS = [
  { name: "H100 SXM", vram: 80, bw: 3.35, fp8: 3958, tdp: 700, price: 30000, cloud: 2.0 },
  { name: "H200 SXM", vram: 141, bw: 4.8, fp8: 3958, tdp: 700, price: 35000, cloud: 2.3 },
  { name: "B200 SXM", vram: 192, bw: 8.0, fp8: 9000, tdp: 1000, price: 47000, cloud: 3.6 },
];

const OPEN_MODELS = MODELS_API.filter((m) => m.type === "open");

function calc3YrAPI(model, annualInteractions, inputTokPerInt, outputTokPerInt) {
  const annualInput = annualInteractions * inputTokPerInt;
  const annualOutput = annualInteractions * outputTokPerInt;
  const inference = (annualInput / 1e6) * model.input + (annualOutput / 1e6) * model.output;
  const hcY1 = 57928, hcY23 = 20592, rag = 3000;
  const y1 = inference + hcY1 + rag;
  const y2 = inference + hcY23 + rag;
  return { y1, y2, y3: y2, total: y1 + y2 * 2, inference: inference * 3, hc: hcY1 + hcY23 * 2, rag: rag * 3, label: "Metered API" };
}

function calc3YrIaaS(gpu, numGpus) {
  const gpuCost = numGpus * gpu.cloud * 8760;
  const hcY1 = 76960, hcY23 = 33280, rag = 3000;
  const y1 = gpuCost + hcY1 + rag;
  const y2 = gpuCost + hcY23 + rag;
  return { y1, y2, y3: y2, total: y1 + y2 * 2, compute: gpuCost * 3, hc: hcY1 + hcY23 * 2, rag: rag * 3, label: "IaaS Cloud" };
}

function calc3YrOnPrem(gpu, numGpus) {
  const capex = numGpus * gpu.price + 38000;
  const elec = numGpus * (gpu.tdp / 1000) * 1.5 * 0.12 * 8760;
  const facility = elec + 5000 + 3600;
  const hcY1 = 76960, hcY23 = 33280, rag = 3000;
  const y1 = capex + facility + hcY1 + rag;
  const y2 = facility + hcY23 + rag;
  return { y1, y2, y3: y2, total: y1 + y2 * 2, capex, facility: facility * 3, hc: hcY1 + hcY23 * 2, rag: rag * 3, label: "On-Premise" };
}

function getMinGpus(model, gpu) {
  if (!model) return 1;
  return Math.max(1, Math.ceil(model.params / gpu.vram));
}
function smartDefault(minG) { return Math.max(minG, Math.min(8, minG <= 4 ? 4 : 8)); }

const fmt = (v) => v >= 1e6 ? `$${(v / 1e6).toFixed(2)}M` : v >= 1e3 ? `$${(v / 1e3).toFixed(1)}K` : `$${Math.round(v)}`;
const fmtShort = (v) => v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(0)}K` : `${Math.round(v)}`;

const C = { api: "#2563eb", iaas: "#7c3aed", onprem: "#059669", bg: "#0f1117", card: "#181c25", border: "#2a2f3d", text: "#e2e4e9", muted: "#8b8fa3", accent: "#60a5fa" };

const caseFitColor = (cf) => ({ "Best-in-class": "#22c55e", "Recommended": "#3b82f6", "Viable": "#a78bfa", "Risky": "#f59e0b" }[cf] || "#ef4444");

function Slider({ label, value, onChange, min, max, step = 1, format, suffix = "" }) {
  const pct = ((value - min) / (max - min)) * 100;
  return (
    <div style={{ marginBottom: 13 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
        <span style={{ fontSize: 11, color: C.muted }}>{label}</span>
        <span style={{ fontSize: 12, color: C.accent, fontWeight: 600, fontVariantNumeric: "tabular-nums" }}>
          {format ? format(value) : value.toLocaleString()}{suffix}
        </span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ width: "100%", height: 5, appearance: "none", borderRadius: 3, cursor: "pointer",
          background: `linear-gradient(to right, ${C.accent} 0%, ${C.accent} ${pct}%, ${C.border} ${pct}%, ${C.border} 100%)` }} />
    </div>
  );
}

function BarChart({ data, maxVal }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      {data.map((d, i) => (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ width: 68, fontSize: 11, color: C.muted, textAlign: "right", flexShrink: 0 }}>{d.label}</span>
          <div style={{ flex: 1, height: 26, background: C.border, borderRadius: 4, overflow: "hidden", position: "relative" }}>
            <div style={{ width: `${Math.max(1, (d.value / maxVal) * 100)}%`, height: "100%",
              background: `linear-gradient(90deg, ${d.color}, ${d.color}cc)`, borderRadius: 4, transition: "width 0.4s cubic-bezier(0.16,1,0.3,1)" }} />
            <span style={{ position: "absolute", right: 8, top: "50%", transform: "translateY(-50%)",
              fontSize: 11, fontWeight: 600, color: C.text, fontVariantNumeric: "tabular-nums" }}>{fmt(d.value)}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

function MiniLine({ points, colors, labels, width = 440, height = 170 }) {
  const maxY = Math.max(...points.flat());
  const pad = { t: 10, r: 10, b: 24, l: 50 };
  const w = width - pad.l - pad.r, h = height - pad.t - pad.b, xStep = w / 2;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", maxWidth: width }}>
      {[0, 0.25, 0.5, 0.75, 1].map((f, i) => (
        <g key={i}>
          <line x1={pad.l} x2={width - pad.r} y1={pad.t + h * (1 - f)} y2={pad.t + h * (1 - f)} stroke={C.border} strokeWidth={0.5} />
          <text x={pad.l - 6} y={pad.t + h * (1 - f) + 4} textAnchor="end" fill={C.muted} fontSize={9}>{fmtShort(maxY * f)}</text>
        </g>
      ))}
      {["Y1", "Y2", "Y3"].map((l, i) => (
        <text key={i} x={pad.l + xStep * i} y={height - 4} textAnchor="middle" fill={C.muted} fontSize={10}>{l}</text>
      ))}
      {points.map((series, si) => {
        const pts = series.map((v, i) => `${pad.l + xStep * i},${pad.t + h * (1 - v / maxY)}`).join(" ");
        return (<g key={si}>
          <polyline points={pts} fill="none" stroke={colors[si]} strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />
          {series.map((v, i) => (<circle key={i} cx={pad.l + xStep * i} cy={pad.t + h * (1 - v / maxY)} r={3.5} fill={colors[si]} stroke={C.card} strokeWidth={1.5} />))}
        </g>);
      })}
      <g transform={`translate(${pad.l + 4}, ${pad.t + 4})`}>
        {labels.map((l, i) => (<g key={i} transform={`translate(${i * 80}, 0)`}><rect width={8} height={8} rx={2} fill={colors[i]} /><text x={12} y={8} fill={C.muted} fontSize={9}>{l}</text></g>))}
      </g>
    </svg>
  );
}

function SensChart({ scenarioFn, paramRange, paramFormat, width = 440, height = 180 }) {
  const results = paramRange.map((v) => { const s = scenarioFn(v); return { param: v, api: s.api.total, iaas: s.iaas.total, onprem: s.onprem.total }; });
  const maxY = Math.max(...results.flatMap((r) => [r.api, r.iaas, r.onprem]));
  const pad = { t: 10, r: 10, b: 28, l: 54 };
  const w = width - pad.l - pad.r, h = height - pad.t - pad.b, xStep = w / (results.length - 1);
  const makePath = (key) => results.map((r, i) => `${i === 0 ? "M" : "L"}${pad.l + xStep * i},${pad.t + h * (1 - r[key] / maxY)}`).join(" ");
  const labelIdxs = [0, Math.floor(results.length / 2), results.length - 1];
  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", maxWidth: width }}>
      {[0, 0.5, 1].map((f, i) => (<g key={i}>
        <line x1={pad.l} x2={width - pad.r} y1={pad.t + h * (1 - f)} y2={pad.t + h * (1 - f)} stroke={C.border} strokeWidth={0.5} />
        <text x={pad.l - 6} y={pad.t + h * (1 - f) + 4} textAnchor="end" fill={C.muted} fontSize={9}>{fmtShort(maxY * f)}</text>
      </g>))}
      {labelIdxs.map((idx) => (
        <text key={idx} x={pad.l + xStep * idx} y={height - 4} textAnchor="middle" fill={C.muted} fontSize={9}>
          {paramFormat ? paramFormat(results[idx].param) : results[idx].param}
        </text>
      ))}
      <path d={makePath("api")} fill="none" stroke={C.api} strokeWidth={2.5} />
      <path d={makePath("iaas")} fill="none" stroke={C.iaas} strokeWidth={2.5} />
      <path d={makePath("onprem")} fill="none" stroke={C.onprem} strokeWidth={2.5} />
    </svg>
  );
}

function Legend() {
  return (<div style={{ display: "flex", gap: 16, marginTop: 8, justifyContent: "center" }}>
    {[["API", C.api], ["IaaS", C.iaas], ["On-Prem", C.onprem]].map(([l, c]) => (
      <div key={l} style={{ display: "flex", alignItems: "center", gap: 4 }}>
        <div style={{ width: 10, height: 3, background: c, borderRadius: 2 }} /><span style={{ fontSize: 10, color: C.muted }}>{l}</span>
      </div>
    ))}
  </div>);
}

const cardStyle = { background: C.card, borderRadius: 12, padding: 16, border: `1px solid ${C.border}` };
const sectionH = { fontSize: 10, color: C.accent, margin: "0 0 10px", textTransform: "uppercase", letterSpacing: "0.08em", fontWeight: 700 };

function GpuModelPanel({ title, color, modelIdx, setModelIdx, gpuIdx, setGpuIdx, numGpus, setNumGpus, minGpu, gpu, model }) {
  return (
    <div style={{ ...cardStyle, borderLeft: `3px solid ${color}` }}>
      <h3 style={{ ...sectionH, color }}>{title}</h3>
      <label style={{ fontSize: 10, color: C.muted, display: "block", marginBottom: 3 }}>Open-source model</label>
      <select value={modelIdx} onChange={(e) => setModelIdx(Number(e.target.value))} style={{ marginBottom: 8 }}>
        {OPEN_MODELS.map((m, i) => (<option key={i} value={i}>{m.name} ({m.params}B{m.moe ? `, ${m.active}B active` : ""})</option>))}
      </select>
      <label style={{ fontSize: 10, color: C.muted, display: "block", marginBottom: 3 }}>GPU</label>
      <select value={gpuIdx} onChange={(e) => setGpuIdx(Number(e.target.value))} style={{ marginBottom: 8 }}>
        {GPUS.map((g, i) => (<option key={i} value={i}>{g.name} — {g.vram}GB · ${g.cloud}/hr · ${(g.price / 1000).toFixed(0)}K buy</option>))}
      </select>
      <Slider label={`GPUs (min ${minGpu} for model)`} value={numGpus} onChange={setNumGpus} min={minGpu} max={8} step={1} />
      <div style={{ fontSize: 10, color: C.muted, lineHeight: 1.5 }}>
        VRAM: {numGpus * gpu.vram}GB / Need: {model.params}GB
        {" · "}{model.thinking ? "✅ Thinking" : "❌ No thinking"}
        {" · "}<span style={{ color: caseFitColor(model.caseFit) }}>{model.caseFit}</span>
      </div>
    </div>
  );
}

export default function NivartaSimulator() {
  const [cases, setCases] = useState(11172);
  const [adoption, setAdoption] = useState(0.65);
  const [promptsPerCase, setPromptsPerCase] = useState(3.5);
  const [visits, setVisits] = useState(2);
  const [ragTokens, setRagTokens] = useState(0);
  const [thinkingTokens, setThinkingTokens] = useState(1500);
  const [responseTokens, setResponseTokens] = useState(400);
  const [systemTokens, setSystemTokens] = useState(500);
  const [promptTokens, setPromptTokens] = useState(50);

  const [apiModelIdx, setApiModelIdx] = useState(16);
  const apiModel = MODELS_API[apiModelIdx];

  const [iaasModelIdx, setIaasModelIdx] = useState(9);
  const [iaasGpuIdx, setIaasGpuIdx] = useState(2);
  const [iaasGpuOvr, setIaasGpuOvr] = useState(null);
  const iaasModel = OPEN_MODELS[iaasModelIdx];
  const iaasGpu = GPUS[iaasGpuIdx];
  const iaasMinG = getMinGpus(iaasModel, iaasGpu);
  const iaasNumG = iaasGpuOvr !== null ? Math.max(iaasMinG, iaasGpuOvr) : smartDefault(iaasMinG);

  const [opModelIdx, setOpModelIdx] = useState(9);
  const [opGpuIdx, setOpGpuIdx] = useState(2);
  const [opGpuOvr, setOpGpuOvr] = useState(null);
  const opModel = OPEN_MODELS[opModelIdx];
  const opGpu = GPUS[opGpuIdx];
  const opMinG = getMinGpus(opModel, opGpu);
  const opNumG = opGpuOvr !== null ? Math.max(opMinG, opGpuOvr) : smartDefault(opMinG);

  const annualInteractions = cases * adoption * promptsPerCase * visits;
  const inputTokPerInt = promptTokens + systemTokens + ragTokens;
  const outputTokPerInt = (apiModel.thinking ? thinkingTokens : 0) + responseTokens;

  const api = useMemo(() => calc3YrAPI(apiModel, annualInteractions, inputTokPerInt, outputTokPerInt), [apiModel, annualInteractions, inputTokPerInt, outputTokPerInt]);
  const iaas = useMemo(() => calc3YrIaaS(iaasGpu, iaasNumG), [iaasGpu, iaasNumG]);
  const onprem = useMemo(() => calc3YrOnPrem(opGpu, opNumG), [opGpu, opNumG]);

  const winner = api.total <= iaas.total && api.total <= onprem.total ? "api" : onprem.total <= iaas.total ? "onprem" : "iaas";
  const winnerLabel = { api: "Metered API", iaas: "IaaS Cloud", onprem: "On-Premise" }[winner];
  const winnerColor = { api: C.api, iaas: C.iaas, onprem: C.onprem }[winner];
  const maxTCO = Math.max(api.total, iaas.total, onprem.total);
  const minTCO = Math.min(api.total, iaas.total, onprem.total);

  const cumApi = [api.y1, api.y1 + api.y2, api.total];
  const cumIaas = [iaas.y1, iaas.y1 + iaas.y2, iaas.total];
  const cumOnprem = [onprem.y1, onprem.y1 + onprem.y2, onprem.total];

  const buildScenario = (overrides) => {
    const c = overrides.cases ?? cases, a = overrides.adoption ?? adoption;
    const r = overrides.ragTokens ?? ragTokens, th = overrides.thinkingTokens ?? thinkingTokens;
    const ai = c * a * promptsPerCase * visits;
    const ipt = promptTokens + systemTokens + r;
    const opt = (apiModel.thinking ? th : 0) + responseTokens;
    return { api: calc3YrAPI(apiModel, ai, ipt, opt), iaas: calc3YrIaaS(iaasGpu, iaasNumG), onprem: calc3YrOnPrem(opGpu, opNumG) };
  };

  return (
    <div style={{ fontFamily: "'JetBrains Mono', 'SF Mono', 'Fira Code', monospace", background: C.bg, color: C.text, minHeight: "100vh", padding: "20px 16px" }}>
      <style>{`
        input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px; height: 14px; border-radius: 50%; background: ${C.accent}; border: 2px solid ${C.bg}; cursor: pointer; margin-top: -5px; }
        select { background: ${C.card}; color: ${C.text}; border: 1px solid ${C.border}; border-radius: 6px; padding: 5px 8px; font-size: 11px; font-family: inherit; cursor: pointer; width: 100%; }
        select:focus { outline: 1px solid ${C.accent}; }
        * { box-sizing: border-box; }
      `}</style>

      <div style={{ maxWidth: 1200, margin: "0 auto" }}>
        <div style={{ marginBottom: 18 }}>
          <h1 style={{ fontSize: 18, fontWeight: 800, margin: 0, letterSpacing: "-0.02em" }}>Nivarta Deployment Tradeoff Simulator</h1>
          <p style={{ fontSize: 11, color: C.muted, margin: "4px 0 0" }}>Configure each option independently. Adjust volume, tokens, model, and GPU to explore crossover points.</p>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "270px 1fr", gap: 14, alignItems: "start" }}>
          {/* LEFT CONTROLS */}
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={cardStyle}>
              <h3 style={sectionH}>Operational Volume</h3>
              <Slider label="Cases / year" value={cases} onChange={setCases} min={1000} max={200000} step={500} />
              <Slider label="AI adoption" value={adoption} onChange={setAdoption} min={0.1} max={1} step={0.05} format={(v) => `${Math.round(v * 100)}%`} />
              <Slider label="Prompts / case" value={promptsPerCase} onChange={setPromptsPerCase} min={1} max={10} step={0.5} />
              <Slider label="Visits / case" value={visits} onChange={setVisits} min={1} max={5} step={1} />
              <div style={{ fontSize: 10, color: C.muted, borderTop: `1px solid ${C.border}`, paddingTop: 6, marginTop: 2 }}>
                {Math.round(annualInteractions).toLocaleString()} interactions/year
              </div>
            </div>

            <div style={cardStyle}>
              <h3 style={sectionH}>Token Sizing (shared)</h3>
              <Slider label="RAG context tokens" value={ragTokens} onChange={setRagTokens} min={0} max={40000} step={1000} />
              <Slider label="Thinking tokens" value={thinkingTokens} onChange={setThinkingTokens} min={0} max={8000} step={250} />
              <Slider label="Response tokens" value={responseTokens} onChange={setResponseTokens} min={100} max={2000} step={50} />
              <Slider label="System prompt" value={systemTokens} onChange={setSystemTokens} min={100} max={2000} step={50} />
              <div style={{ fontSize: 10, color: C.muted, borderTop: `1px solid ${C.border}`, paddingTop: 6, marginTop: 2 }}>
                {inputTokPerInt.toLocaleString()} in · {outputTokPerInt.toLocaleString()} out per interaction
              </div>
            </div>

            {/* Option A */}
            <div style={{ ...cardStyle, borderLeft: `3px solid ${C.api}` }}>
              <h3 style={{ ...sectionH, color: C.api }}>Option A · Metered API</h3>
              <select value={apiModelIdx} onChange={(e) => setApiModelIdx(Number(e.target.value))}>
                {MODELS_API.map((m, i) => (<option key={i} value={i}>{m.name} — ${m.input} / ${m.output} MTok</option>))}
              </select>
              <div style={{ fontSize: 10, color: C.muted, marginTop: 5 }}>
                <span style={{ color: caseFitColor(apiModel.caseFit) }}>{apiModel.caseFit}</span>
                {" · "}{apiModel.thinking ? "✅ Think" : "❌ No think"}
                {apiModel.type === "proprietary" && " · Proprietary"}
              </div>
            </div>

            {/* Option B: IaaS */}
            <GpuModelPanel title="Option B · IaaS Cloud" color={C.iaas}
              modelIdx={iaasModelIdx} setModelIdx={(v) => { setIaasModelIdx(v); setIaasGpuOvr(null); }}
              gpuIdx={iaasGpuIdx} setGpuIdx={(v) => { setIaasGpuIdx(v); setIaasGpuOvr(null); }}
              numGpus={iaasNumG} setNumGpus={setIaasGpuOvr} minGpu={iaasMinG} gpu={iaasGpu} model={iaasModel} />

            {/* Option B2: On-Prem */}
            <GpuModelPanel title="Option B2 · On-Premise" color={C.onprem}
              modelIdx={opModelIdx} setModelIdx={(v) => { setOpModelIdx(v); setOpGpuOvr(null); }}
              gpuIdx={opGpuIdx} setGpuIdx={(v) => { setOpGpuIdx(v); setOpGpuOvr(null); }}
              numGpus={opNumG} setNumGpus={setOpGpuOvr} minGpu={opMinG} gpu={opGpu} model={opModel} />
          </div>

          {/* RIGHT RESULTS */}
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ ...cardStyle, display: "flex", alignItems: "center", justifyContent: "space-between",
              background: `linear-gradient(135deg, ${winnerColor}11, ${C.card})`, borderColor: `${winnerColor}44` }}>
              <div>
                <div style={{ fontSize: 10, color: C.muted, textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 3 }}>Lowest 3-Year TCO</div>
                <div style={{ fontSize: 22, fontWeight: 800, color: winnerColor }}>{winnerLabel}</div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontSize: 22, fontWeight: 800, color: winnerColor }}>{fmt(minTCO)}</div>
                <div style={{ fontSize: 10, color: C.muted }}>vs {fmt(maxTCO)} worst ({Math.round(((maxTCO / minTCO) - 1) * 100)}% more)</div>
              </div>
            </div>

            <div style={cardStyle}>
              <h3 style={{ ...sectionH, color: C.muted }}>3-Year TCO Comparison</h3>
              <BarChart data={[
                { label: "API", value: api.total, color: C.api },
                { label: "IaaS", value: iaas.total, color: C.iaas },
                { label: "On-Prem", value: onprem.total, color: C.onprem },
              ]} maxVal={maxTCO} />
            </div>

            <div style={cardStyle}>
              <h3 style={{ ...sectionH, color: C.muted }}>Cumulative Cost Over 3 Years</h3>
              <MiniLine points={[cumApi, cumIaas, cumOnprem]} colors={[C.api, C.iaas, C.onprem]} labels={["API", "IaaS", "On-Prem"]} />
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
              {[
                { d: api, color: C.api, key: "api", items: [["Inference (3yr)", api.inference], ["Human Capital", api.hc], ["RAG", api.rag]],
                  sub: `${apiModel.name}` },
                { d: iaas, color: C.iaas, key: "iaas", items: [["GPU Compute (3yr)", iaas.compute], ["Human Capital", iaas.hc], ["RAG", iaas.rag]],
                  sub: `${iaasModel.name} · ${iaasNumG}× ${iaasGpu.name}` },
                { d: onprem, color: C.onprem, key: "onprem", items: [["CapEx (hw)", onprem.capex], ["Facility (3yr)", onprem.facility], ["HC", onprem.hc], ["RAG", onprem.rag]],
                  sub: `${opModel.name} · ${opNumG}× ${opGpu.name}` },
              ].map(({ d, color, key, items, sub }) => (
                <div key={key} style={{ ...cardStyle, padding: 14, borderColor: winner === key ? `${color}66` : C.border }}>
                  <div style={{ fontSize: 11, fontWeight: 700, color, marginBottom: 2 }}>{d.label}</div>
                  <div style={{ fontSize: 9, color: C.muted, marginBottom: 8 }}>{sub}</div>
                  {items.map(([label, val], i) => (
                    <div key={i} style={{ display: "flex", justifyContent: "space-between", fontSize: 10, marginBottom: 3 }}>
                      <span style={{ color: C.muted }}>{label}</span>
                      <span style={{ fontVariantNumeric: "tabular-nums" }}>{fmt(val)}</span>
                    </div>
                  ))}
                  <div style={{ borderTop: `1px solid ${C.border}`, marginTop: 6, paddingTop: 6, display: "flex", justifyContent: "space-between", fontSize: 12, fontWeight: 700 }}>
                    <span>Total</span><span style={{ color }}>{fmt(d.total)}</span>
                  </div>
                  <div style={{ fontSize: 9, color: C.muted, marginTop: 5 }}>Y1: {fmt(d.y1)} · Y2-3: {fmt(d.y2)}/yr</div>
                </div>
              ))}
            </div>

            <div style={cardStyle}>
              <h3 style={{ ...sectionH, color: C.muted }}>Sensitivity: RAG Context Tokens</h3>
              <p style={{ fontSize: 10, color: C.muted, margin: "0 0 8px" }}>API cost scales with tokens; self-hosted stays flat</p>
              <SensChart scenarioFn={(r) => buildScenario({ ragTokens: r })}
                paramRange={[0, 2000, 5000, 8000, 12000, 16000, 20000, 25000, 30000, 35000, 40000]}
                paramFormat={(v) => `${(v / 1000).toFixed(0)}K`} />
              <Legend />
            </div>

            <div style={cardStyle}>
              <h3 style={{ ...sectionH, color: C.muted }}>Sensitivity: Case Volume</h3>
              <p style={{ fontSize: 10, color: C.muted, margin: "0 0 8px" }}>Scale cases to find where API cost overtakes fixed GPU infrastructure</p>
              <SensChart scenarioFn={(c) => buildScenario({ cases: c })}
                paramRange={[2000, 10000, 25000, 50000, 75000, 100000, 125000, 150000, 175000, 200000]}
                paramFormat={(v) => `${(v / 1000).toFixed(0)}K`} />
              <Legend />
            </div>

            <div style={{ ...cardStyle, background: `linear-gradient(135deg, ${C.card}, #1a1e2e)`, borderColor: C.accent + "33" }}>
              <h3 style={{ ...sectionH, color: C.accent }}>Key Tradeoff Insights</h3>
              <div style={{ fontSize: 11, lineHeight: 1.7, color: C.muted }}>
                {api.total < iaas.total && api.total < onprem.total ? (<>
                  <p style={{ margin: "0 0 6px" }}>
                    <strong style={{ color: C.api }}>Metered API wins</strong> — at {Math.round(annualInteractions).toLocaleString()} interactions/yr
                    with {inputTokPerInt.toLocaleString()} input tokens, inference is only <strong style={{ color: C.text }}>{fmt(api.inference)}</strong> over 3 years.
                    That's far below IaaS GPU rental ({fmt(iaas.compute)}) or On-Prem CapEx ({fmt(onprem.capex)}).
                  </p>
                  <p style={{ margin: 0 }}>To flip: increase RAG tokens (API scales linearly), raise case volume, or pick a pricier model. The crossover occurs when annual inference approaches ~{fmt(Math.min(iaas.y2, onprem.y2))}/year.</p>
                </>) : onprem.total < iaas.total ? (<>
                  <p style={{ margin: "0 0 6px" }}>
                    <strong style={{ color: C.onprem }}>On-Premise wins</strong> — CapEx of {fmt(onprem.capex)} amortizes below IaaS rental of {fmt(iaas.compute / 3)}/year. Saves {fmt(iaas.total - onprem.total)} vs IaaS over 3 years.
                  </p>
                  <p style={{ margin: 0 }}>Tradeoff: On-Prem has highest Year 1 ({fmt(onprem.y1)}). If cash flow matters more than TCO, IaaS spreads cost evenly.</p>
                </>) : (<>
                  <p style={{ margin: "0 0 6px" }}>
                    <strong style={{ color: C.iaas }}>IaaS Cloud wins</strong> — cloud rental undercuts CapEx amortization when GPU count is low or hardware costs are high. Saves {fmt(onprem.total - iaas.total)} vs On-Prem.
                  </p>
                  <p style={{ margin: 0 }}>Extending beyond 3 years would likely favor On-Prem as hardware CapEx amortizes further.</p>
                </>)}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
