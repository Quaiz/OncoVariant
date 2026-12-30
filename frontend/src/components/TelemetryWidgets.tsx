import { useState, useEffect, useRef } from "react";

export const API_BASE = "http://localhost:8000";

export function DnaSequencerSimulator({ speed = 100 }: { speed?: number }) {
  const [seq, setSeq] = useState<string[]>([]);

  useEffect(() => {
    const bases = ["A", "T", "C", "G"];
    setSeq(Array.from({ length: 24 }, () => bases[Math.floor(Math.random() * 4)]));

    const interval = setInterval(() => {
      setSeq((prev) => {
        const next = [...prev.slice(1)];
        next.push(bases[Math.floor(Math.random() * 4)]);
        return next;
      });
    }, speed);

    return () => clearInterval(interval);
  }, [speed]);

  return (
    <div className="font-mono-hud text-[10px] tracking-wider text-slate-500 bg-[#080b0f] border border-slate-900 px-3 py-1.5 rounded flex items-center gap-1.5 select-none">
      <span className="text-[9px] text-[#9eff00] animate-pulse">// LIVE_EXOME_FEED:</span>
      <div className="flex gap-1 overflow-hidden max-w-[120px] md:max-w-[200px]">
        {seq.map((base, idx) => {
          const isMutated = idx === 12;
          return (
            <span
              key={idx}
              className={
                isMutated
                  ? "text-rose-500 font-extrabold animate-pulse"
                  : idx % 5 === 0
                    ? "text-[#9eff00]"
                    : "text-slate-400"
              }
            >
              {base}
            </span>
          );
        })}
      </div>
    </div>
  );
}

export function SystemTelemetryWidget() {
  const [tel, setTel] = useState<any>(null);

  useEffect(() => {
    let active = true;
    const fetchTelemetry = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/telemetry`);
        if (res.ok && active) {
          setTel(await res.json());
        }
      } catch {
        // Ignore transient errors during backend restarts
      }
    };
    fetchTelemetry();
    const interval = setInterval(fetchTelemetry, 2500);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  const gpuTemp = tel?.gpu_temp_c;
  const loadPct =
    tel?.gpu_util_pct !== null && tel?.gpu_util_pct !== undefined
      ? tel.gpu_util_pct
      : tel?.cpu_pct ?? 0;
  const loadLabel =
    tel?.gpu_util_pct !== null && tel?.gpu_util_pct !== undefined
      ? "GPU COMPUTE LOAD"
      : "CPU COMPUTE LOAD";
  const vramUsed = tel?.vram_used_gb ?? 0;
  const vramTotal = tel?.vram_total_gb || 4.0;
  const vramPct = Math.min(100, (vramUsed / Math.max(0.1, vramTotal)) * 100);

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-4 bg-[#080b0f] p-4 border border-slate-800 rounded font-mono-hud text-xs">
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">GPU CORE TEMPERATURE (LIVE)</span>
        <div className="flex items-center gap-2">
          <div className="w-full bg-slate-900 h-1.5 rounded overflow-hidden">
            <div
              className="bg-amber-500 h-full transition-all duration-700"
              style={{ width: `${gpuTemp ? Math.min(100, gpuTemp) : 0}%` }}
            ></div>
          </div>
          <span className={gpuTemp && gpuTemp > 75 ? "text-amber-400 font-bold" : "text-slate-300"}>
            {gpuTemp !== null && gpuTemp !== undefined ? `${gpuTemp}°C` : "N/A"}
          </span>
        </div>
      </div>
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">{loadLabel}</span>
        <div className="flex items-center gap-2">
          <div className="w-full bg-slate-900 h-1.5 rounded overflow-hidden">
            <div
              className="bg-[#9eff00] h-full transition-all duration-700"
              style={{ width: `${Math.min(100, loadPct)}%` }}
            ></div>
          </div>
          <span className="text-slate-300">{Math.round(loadPct)}%</span>
        </div>
      </div>
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">
          VRAM ({tel?.gpu_name ? tel.gpu_name.replace("NVIDIA GeForce ", "") : "CUDA"})
        </span>
        <div className="flex items-center gap-2">
          <div className="w-full bg-slate-900 h-1.5 rounded overflow-hidden">
            <div
              className="bg-sky-500 h-full transition-all duration-700"
              style={{ width: `${vramPct}%` }}
            ></div>
          </div>
          <span className="text-slate-300 whitespace-nowrap">
            {vramUsed.toFixed(1)}/{vramTotal.toFixed(1)}G
          </span>
        </div>
      </div>
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">HOST CPU / RAM</span>
        <div className="flex justify-between items-center text-emerald-400 font-bold">
          <span>{tel ? `${tel.cpu_threads}T` : "..."}</span>
          <span className="text-slate-300">
            {tel ? `${tel.ram_used_gb.toFixed(1)}/${tel.ram_total_gb.toFixed(0)} GB` : "--"}
          </span>
        </div>
      </div>
    </div>
  );
}

export function NeuralTopologyMap() {
  return (
    <div className="bg-[#080b0f] p-5 border border-slate-800 rounded font-mono-hud text-xs space-y-4">
      <div className="text-slate-400 text-[10px] uppercase tracking-widest">
        // ONCOVARIANT_V2 // SIAMESE_FOUNDATION_MODEL_SCHEMATIC
      </div>
      <div className="flex flex-col md:flex-row items-center justify-between gap-2 overflow-x-auto py-2">
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[125px]">
          <div className="text-[10px] text-slate-500">SIAMESE INPUT</div>
          <div className="font-bold text-white text-[11px]">Ref & Alt (510bp)</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[125px]">
          <div className="text-[10px] text-slate-500">TOKENIZER</div>
          <div className="font-bold text-white text-[11px]">6-mer (86 Tokens)</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-slate-900 px-3 py-2 border border-[#9eff00]/30 rounded text-center min-w-[165px] relative overflow-hidden">
          <div className="absolute top-0 right-0 w-2 h-2 bg-[#9eff00]/40 rounded-bl"></div>
          <div className="text-[10px] text-[#9eff00]">NT-V2-50M + LoRA (r=8)</div>
          <div className="font-bold text-white text-[11px]">12-Layer ESM (850 Species)</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-[#9eff00]/10 px-3 py-2 border border-[#9eff00]/30 rounded text-center min-w-[155px] relative">
          <span className="absolute -top-1 -right-1 flex h-2 w-2">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-rose-400 opacity-75"></span>
            <span className="relative inline-flex rounded-full h-2 w-2 bg-rose-500"></span>
          </span>
          <div className="text-[10px] text-rose-400 font-bold font-mono-hud">DELTA FUSION + LLR</div>
          <div className="font-bold text-rose-400 text-[11px]">e_alt - e_ref + MLM LLR</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[130px]">
          <div className="text-[10px] text-slate-500">CLINICAL OUTPUT</div>
          <div className="font-bold text-sky-400 text-[11px]">P(Pathogenic) + XAI</div>
        </div>
      </div>
    </div>
  );
}

export function TrainingHeartbeatTelemetry({
  isTraining,
  batchMetrics = [],
}: {
  isTraining: boolean;
  batchMetrics?: { loss: number; speed: number }[];
}) {
  const length = 60;
  const [points, setPoints] = useState<number[]>(Array.from({ length: length + 2 }, () => 0));

  const bufferRef = useRef<number[]>([]);
  const lastValRef = useRef(0);
  const [currentSpeed, setCurrentSpeed] = useState(0);

  const avgSpeedRef = useRef(50);
  const maxDevRef = useRef(10);

  const pulsePhaseRef = useRef(-1);
  const pulseAmpRef = useRef(0);
  const EKG_SHAPE = [0.08, -0.15, 0.85, -0.45, 0.2, 0.08, -0.03, 0];

  useEffect(() => {
    if (isTraining && batchMetrics && batchMetrics.length > 0) {
      const speeds = batchMetrics.map((m) => m.speed);
      const lastVal = lastValRef.current;
      let newItems = speeds;

      if (lastVal > 0) {
        const overlapIndex = speeds.indexOf(lastVal);
        if (overlapIndex !== -1) {
          newItems = speeds.slice(overlapIndex + 1);
        } else {
          newItems = speeds.slice(-15);
        }
      }

      if (newItems.length > 0) {
        bufferRef.current = [...bufferRef.current, ...newItems];
        if (bufferRef.current.length > 100) {
          bufferRef.current = bufferRef.current.slice(-100);
        }
        lastValRef.current = speeds[speeds.length - 1];
      }

      const avg = speeds.reduce((a, b) => a + b, 0) / speeds.length;
      avgSpeedRef.current = avg > 0 ? avg : 50;

      const deviations = speeds.map((s) => Math.abs(s - avgSpeedRef.current));
      const maxDev = Math.max(...deviations, avgSpeedRef.current * 0.15, 1.0);
      maxDevRef.current = maxDev;

      setCurrentSpeed(speeds[speeds.length - 1]);
    } else if (!isTraining) {
      bufferRef.current = [];
      lastValRef.current = 0;
      setCurrentSpeed(0);
    }
  }, [batchMetrics, isTraining]);

  const [scrollOffset, setScrollOffset] = useState(0);
  const scrollOffsetRef = useRef(0);
  const pointsRef = useRef<number[]>(Array.from({ length: length + 2 }, () => 0));

  const width = 300;
  const height = 80;
  const padding = 10;
  const stepX = (width - padding * 2) / (length - 1);
  const scrollDuration = 80;

  useEffect(() => {
    let animationFrameId: number;
    let lastTime = performance.now();

    const tick = (time: number) => {
      const elapsed = time - lastTime;
      lastTime = time;

      const pixelsPerMs = stepX / scrollDuration;
      scrollOffsetRef.current += elapsed * pixelsPerMs;

      if (scrollOffsetRef.current >= stepX) {
        let stepsToShift = Math.floor(scrollOffsetRef.current / stepX);
        scrollOffsetRef.current = scrollOffsetRef.current % stepX;
        if (stepsToShift > 2) {
          stepsToShift = 2;
          scrollOffsetRef.current = 0;
        }

        const tempPoints = [...pointsRef.current];
        for (let s = 0; s < stepsToShift; s++) {
          let normalized = 0;
          if (isTraining) {
            let targetVal = avgSpeedRef.current;
            let hasValue = false;

            if (bufferRef.current.length > 0) {
              targetVal = bufferRef.current.shift()!;
              hasValue = true;
            } else {
              targetVal = lastValRef.current || avgSpeedRef.current;
            }

            if (pulsePhaseRef.current >= 0 && pulsePhaseRef.current < EKG_SHAPE.length) {
              normalized = EKG_SHAPE[pulsePhaseRef.current] * pulseAmpRef.current;
              pulsePhaseRef.current += 1;
            } else {
              pulsePhaseRef.current = -1;
              if (hasValue) {
                const relDev = Math.abs(avgSpeedRef.current - targetVal) / Math.max(maxDevRef.current, 1.0);
                pulsePhaseRef.current = 0;
                pulseAmpRef.current = 0.55 + Math.min(0.42, relDev * 0.42);
                normalized = EKG_SHAPE[0] * pulseAmpRef.current;
                pulsePhaseRef.current = 1;
              } else {
                normalized = (Math.random() - 0.5) * 0.04;
              }
            }
          } else {
            normalized = (Math.random() - 0.5) * 0.03;
          }

          tempPoints.shift();
          tempPoints.push(normalized);
        }

        pointsRef.current = tempPoints;
        setPoints(tempPoints);
      }

      setScrollOffset(scrollOffsetRef.current);
      animationFrameId = requestAnimationFrame(tick);
    };

    animationFrameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(animationFrameId);
  }, [isTraining]);

  const pointsStr = points
    .map((val, idx) => {
      const x = padding + (idx - 1) * stepX;
      const y = height / 2 - val * (height / 3);
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <div className="hud-panel p-4 bg-[#080b0f] border border-slate-900 rounded font-mono-hud text-xs relative overflow-hidden select-none">
      <div className="absolute top-2 left-3 flex items-center gap-2">
        <span className="w-1.5 h-1.5 rounded-full bg-[#9eff00] animate-pulse"></span>
        <span className="text-[10px] text-slate-500 tracking-wider">
          {isTraining ? "ACTIVE CORE THROUGHPUT" : "SYSTEM OSCILLOSCOPE // IDLE"}
        </span>
      </div>
      <div className="absolute top-2 right-3 text-right">
        <span className={`text-xs font-bold ${isTraining ? "text-[#9eff00]" : "text-slate-400"}`}>
          {isTraining ? `${Math.round(currentSpeed).toLocaleString()} SEQ/S` : "0 SEQ/S"}
        </span>
      </div>

      <div
        className="absolute inset-0 opacity-10 pointer-events-none"
        style={{
          backgroundImage:
            "linear-gradient(to right, #9eff00 1px, transparent 1px), linear-gradient(to bottom, #9eff00 1px, transparent 1px)",
          backgroundSize: "10px 10px",
        }}
      ></div>

      <div className="h-20 flex items-end justify-center mt-4 relative overflow-hidden">
        <svg className="w-full h-full overflow-hidden" viewBox={`0 0 ${width} ${height}`}>
          <line x1="0" y1={height / 2} x2={width} y2={height / 2} stroke="#1e293b" strokeWidth="1" strokeDasharray="3 3" />
          <defs>
            <filter id="glow-ecg" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="1.5" result="blur" />
              <feComposite in="SourceGraphic" in2="blur" operator="over" />
            </filter>
            <clipPath id="ecg-clip">
              <rect x={padding} y="0" width={width - padding * 2} height={height} />
            </clipPath>
          </defs>
          <g clipPath="url(#ecg-clip)">
            <polyline
              fill="none"
              stroke="#9eff00"
              strokeWidth="2.5"
              points={pointsStr}
              filter="url(#glow-ecg)"
              style={{ transform: `translate3d(${-scrollOffset}px, 0, 0)` }}
            />
          </g>
        </svg>
      </div>
    </div>
  );
}

export function GeneCell({
  gene,
  aliases,
  isSky = false,
}: {
  gene: string;
  aliases?: string[];
  isSky?: boolean;
}) {
  const parts = gene ? gene.split(";") : ["-"];
  const mainGene = parts[0];
  const allAliases = [...(aliases || []), ...parts.slice(1)].filter(Boolean);

  return (
    <div className="flex flex-col">
      <span className={`font-bold text-xs ${isSky ? "text-sky-400" : "text-[#9eff00]"}`}>{mainGene}</span>
      {allAliases.length > 0 && (
        <span
          className="text-[9px] font-mono text-slate-500 tracking-tighter truncate max-w-[120px]"
          title={allAliases.join(", ")}
        >
          {allAliases.join(", ")}
        </span>
      )}
    </div>
  );
}

export function PhenotypeBadges({ text, phenotypes }: { text: string; phenotypes?: string[] }) {
  const [expanded, setExpanded] = useState(false);

  let items: string[] = phenotypes && phenotypes.length > 0 ? [...phenotypes] : [];
  let aiNote = "";

  if (items.length === 0 && text) {
    let cleanText = text.replace(/^Liên kết bệnh lý:\s*/i, "");
    const aiMatch = cleanText.match(/\[[^\]]*dự đoán xác suất gây bệnh:\s*([^\]]+)\]/);
    if (aiMatch) {
      aiNote = aiMatch[1];
      cleanText = cleanText.replace(/\[[^\]]*dự đoán xác suất gây bệnh:[^\]]+\]/, "").trim();
    }
    items = cleanText
      .split(/[•|;]/)
      .map((s) => s.trim().replace(/^\(\+\d+\s+bệnh lý khác\)$/, ""))
      .filter((s) => s && s.length > 2 && !/^\d+\s+conditions?$/i.test(s));
  } else if (text) {
    const aiMatch = text.match(/\[[^\]]*dự đoán xác suất gây bệnh:\s*([^\]]+)\]/);
    if (aiMatch) aiNote = aiMatch[1];
  }

  if (items.length === 0) {
    return <span className="text-slate-300 text-xs leading-relaxed">{text || "-"}</span>;
  }

  const visibleItems = expanded ? items : items.slice(0, 3);
  const hiddenCount = items.length - visibleItems.length;

  return (
    <div className="space-y-1.5 py-1">
      <div className="flex flex-wrap gap-1.5 items-center">
        {visibleItems.map((item, idx) => (
          <span
            key={idx}
            className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-medium bg-rose-500/10 border border-rose-500/25 text-rose-300 leading-normal"
          >
            {item}
          </span>
        ))}
        {hiddenCount > 0 && !expanded && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setExpanded(true);
            }}
            className="inline-flex items-center px-1.5 py-0.5 rounded text-[9px] font-bold bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition-colors cursor-pointer"
          >
            +{hiddenCount} bệnh lý khác...
          </button>
        )}
        {expanded && items.length > 3 && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setExpanded(false);
            }}
            className="inline-flex items-center px-1.5 py-0.5 rounded text-[9px] font-bold bg-slate-800 hover:bg-slate-700 text-slate-400 border border-slate-700 transition-colors cursor-pointer"
          >
            Thu gọn
          </button>
        )}
      </div>
      {aiNote && (
        <div className="inline-flex items-center gap-1.5 text-[10px] text-cyan-300 bg-cyan-950/40 border border-cyan-800/40 rounded px-2 py-0.5 font-mono-hud">
          <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse"></span>
          AI Xác suất gây bệnh: {aiNote}
        </div>
      )}
    </div>
  );
}
