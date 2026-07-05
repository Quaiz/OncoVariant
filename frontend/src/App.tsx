import { useState, useEffect, useRef } from "react";
import { 
  Activity, Database, Cpu, Layers, AlertTriangle, 
  ShieldAlert, Play, Upload, 
  Users, FileText, Dna, RefreshCw
} from "lucide-react";
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, 
  Legend, ResponsiveContainer, BarChart, Bar, Cell,
  ScatterChart, Scatter
} from "recharts";

const API_BASE = "http://localhost:8000";

function DnaSequencerSimulator({ speed = 100 }: { speed?: number }) {
  const [seq, setSeq] = useState<string[]>([]);
  
  useEffect(() => {
    const bases = ['A', 'T', 'C', 'G'];
    setSeq(Array.from({ length: 24 }, () => bases[Math.floor(Math.random() * 4)]));
    
    const interval = setInterval(() => {
      setSeq(prev => {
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
              className={isMutated ? "text-rose-500 font-extrabold animate-pulse" : idx % 5 === 0 ? "text-[#9eff00]" : "text-slate-400"}
            >
              {base}
            </span>
          );
        })}
      </div>
    </div>
  );
}

function SystemTelemetryWidget() {
  const [gpuTemp, setGpuTemp] = useState(48);
  const [cpuUsage, setCpuUsage] = useState(24);
  const [vram, setVram] = useState(3.2);

  useEffect(() => {
    const interval = setInterval(() => {
      setGpuTemp(prev => Math.max(40, Math.min(75, prev + Math.floor(Math.random() * 5) - 2)));
      setCpuUsage(prev => Math.max(10, Math.min(90, prev + Math.floor(Math.random() * 11) - 5)));
      setVram(prev => Math.max(1.5, Math.min(8.0, prev + (Math.random() * 0.4) - 0.2)));
    }, 2000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-4 bg-[#080b0f] p-4 border border-slate-800 rounded font-mono-hud text-xs">
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">GPU CORE TEMPERATURE</span>
        <div className="flex items-center gap-2">
          <div className="w-full bg-slate-900 h-1.5 rounded overflow-hidden">
            <div className="bg-amber-500 h-full transition-all duration-1000" style={{ width: `${(gpuTemp / 100) * 100}%` }}></div>
          </div>
          <span className={gpuTemp > 65 ? "text-amber-400 font-bold" : "text-slate-300"}>{gpuTemp}°C</span>
        </div>
      </div>
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">NEURAL PROCESSOR LOAD</span>
        <div className="flex items-center gap-2">
          <div className="w-full bg-slate-900 h-1.5 rounded overflow-hidden">
            <div className="bg-[#9eff00] h-full transition-all duration-1000" style={{ width: `${cpuUsage}%` }}></div>
          </div>
          <span className="text-slate-300">{cpuUsage}%</span>
        </div>
      </div>
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">VRAM ALLOCATION</span>
        <div className="flex items-center gap-2">
          <div className="w-full bg-slate-900 h-1.5 rounded overflow-hidden">
            <div className="bg-sky-500 h-full transition-all duration-1000" style={{ width: `${(vram / 8) * 100}%` }}></div>
          </div>
          <span className="text-slate-300">{vram.toFixed(1)} GB</span>
        </div>
      </div>
      <div>
        <span className="text-slate-500 text-[10px] block mb-1">SYS NETWORK THREADS</span>
        <div className="flex justify-between items-center text-emerald-400 font-bold">
          <span>[ ACTIVE ]</span>
          <span className="text-slate-300">16 / 16</span>
        </div>
      </div>
    </div>
  );
}

function NeuralTopologyMap() {
  return (
    <div className="bg-[#080b0f] p-5 border border-slate-800 rounded font-mono-hud text-xs space-y-4">
      <div className="text-slate-400 text-[10px] uppercase tracking-widest">// MODEL_TOPOLOGY_SCHEMATIC</div>
      <div className="flex flex-col md:flex-row items-center justify-between gap-2 overflow-x-auto py-2">
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[120px]">
          <div className="text-[10px] text-slate-500">INPUT</div>
          <div className="font-bold text-white text-[11px]">DNA SEQ (101, 4)</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[140px] relative overflow-hidden">
          <div className="absolute top-0 right-0 w-2 h-2 bg-[#9eff00]/30 rounded-bl"></div>
          <div className="text-[10px] text-slate-500">RESNET CONV1D</div>
          <div className="font-bold text-[#9eff00] text-[11px]">128 Filters (k=9)</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[120px]">
          <div className="text-[10px] text-slate-500">BILSTM</div>
          <div className="font-bold text-white text-[11px]">64 Hidden * 2</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[130px]">
          <div className="text-[10px] text-slate-500">SELF-ATTENTION</div>
          <div className="font-bold text-white text-[11px]">Context Weights</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-[#9eff00]/10 px-3 py-2 border border-[#9eff00]/30 rounded text-center min-w-[140px] relative">
          <span className="absolute -top-1 -right-1 flex h-2 w-2">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-rose-400 opacity-75"></span>
            <span className="relative inline-flex rounded-full h-2 w-2 bg-rose-500"></span>
          </span>
          <div className="text-[10px] text-rose-400 font-bold font-mono-hud">MUTATION JOIN</div>
          <div className="font-bold text-rose-500 text-[11px]">+ Center Base (4)</div>
        </div>
        <div className="text-slate-600 font-bold hidden md:block">→</div>
        <div className="bg-slate-900 px-3 py-2 border border-slate-800 rounded text-center min-w-[110px]">
          <div className="text-[10px] text-slate-500">REGRESSOR</div>
          <div className="font-bold text-sky-400 text-[11px]">Log10(MAF)</div>
        </div>
      </div>
    </div>
  );
}

function TrainingHeartbeatTelemetry({ isTraining, batchMetrics = [] }: { isTraining: boolean; batchMetrics?: { loss: number; speed: number }[] }) {
  const length = 60;
  const [points, setPoints] = useState<number[]>(Array.from({ length: length + 2 }, () => 0));
  
  const bufferRef = useRef<number[]>([]);
  const lastValRef = useRef(0);
  const [currentSpeed, setCurrentSpeed] = useState(0);

  const avgSpeedRef = useRef(1000);
  const maxDevRef = useRef(100);

  const pulsePhaseRef = useRef(-1);
  const pulseAmpRef = useRef(0);
  const EKG_SHAPE = [0.08, -0.15, 0.85, -0.45, 0.2, 0.08, -0.03, 0];

  // Sync batchMetrics into local buffer
  useEffect(() => {
    if (isTraining && batchMetrics && batchMetrics.length > 0) {
      const speeds = batchMetrics.map(m => m.speed);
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
      avgSpeedRef.current = avg > 0 ? avg : 1000;

      const deviations = speeds.map(s => Math.abs(s - avgSpeedRef.current));
      const maxDev = Math.max(...deviations, 50);
      maxDevRef.current = maxDev;

      setCurrentSpeed(speeds[speeds.length - 1]);
    } else if (!isTraining) {
      bufferRef.current = [];
      lastValRef.current = 0;
      setCurrentSpeed(0);
    }
  }, [batchMetrics, isTraining]);

  // Sub-pixel scrolling animation state
  const [scrollOffset, setScrollOffset] = useState(0);
  const scrollOffsetRef = useRef(0);
  const pointsRef = useRef<number[]>(Array.from({ length: length + 2 }, () => 0));

  const width = 300;
  const height = 80;
  const padding = 10;
  const stepX = (width - padding * 2) / (length - 1);
  const scrollDuration = 80; // ms per step

  useEffect(() => {
    let animationFrameId: number;
    let lastTime = performance.now();

    const tick = (time: number) => {
      const elapsed = time - lastTime;
      lastTime = time;

      // Increment scroll offset smoothly based on time elapsed
      const pixelsPerMs = stepX / scrollDuration;
      scrollOffsetRef.current += elapsed * pixelsPerMs;

      // If we have shifted by one full segment, pop and push next point
      if (scrollOffsetRef.current >= stepX) {
        let stepsToShift = Math.floor(scrollOffsetRef.current / stepX);
        scrollOffsetRef.current = scrollOffsetRef.current % stepX;

        // CRITICAL OOM & FREEZE PREVENTION: If the browser tab was minimized or backgrounded,
        // elapsed time can be extremely large. We cap stepsToShift to 2 to avoid crashing Chrome.
        if (stepsToShift > 2) {
          stepsToShift = 2;
          scrollOffsetRef.current = 0;
        }

        let tempPoints = [...pointsRef.current];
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
                const diff = avgSpeedRef.current - targetVal;
                const threshold = maxDevRef.current * 0.15;
                
                if (diff > threshold) {
                  pulsePhaseRef.current = 0;
                  const rawAmp = diff / (maxDevRef.current || 1);
                  pulseAmpRef.current = 0.35 + Math.min(0.5, rawAmp * 0.5);
                  
                  normalized = EKG_SHAPE[0] * pulseAmpRef.current;
                  pulsePhaseRef.current = 1;
                } else {
                  normalized = (Math.random() - 0.5) * 0.02;
                }
              } else {
                normalized = (Math.random() - 0.5) * 0.02;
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

  // Construct points string for the SVG polyline path
  const pointsStr = points
    .map((val, idx) => {
      const x = padding + (idx - 1) * stepX; // Offset left by 1 segment index to cover margin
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
      
      <div className="absolute inset-0 opacity-10 pointer-events-none" style={{
        backgroundImage: "linear-gradient(to right, #9eff00 1px, transparent 1px), linear-gradient(to bottom, #9eff00 1px, transparent 1px)",
        backgroundSize: "10px 10px"
      }}></div>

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
              style={{
                transform: `translate3d(${-scrollOffset}px, 0, 0)`
              }}
            />
          </g>
        </svg>
      </div>
    </div>
  );
}

export default function App() {
  const [mounted, setMounted] = useState(false);
  const [activeTab, setActiveTab] = useState("dashboard");
  const [connected, setConnected] = useState(false);
  const [refStatus, setRefStatus] = useState<any>(null);
  const [vcfList, setVcfList] = useState<string[]>([]);
  const logsContainerRef = useRef<HTMLDivElement>(null);

  // -------------------------------------------------------------
  // TAB 1: MODEL TRAINING STATE
  // -------------------------------------------------------------
  const [trainConfig, setTrainConfig] = useState({
    epochs: 5,
    batch_size: 256,
    max_train_samples: 10000,
    max_val_samples: 2000
  });
  const [trainingInfo, setTrainingInfo] = useState<any>({
    is_training: false,
    current_epoch: 0,
    total_epochs: 0,
    history: [],
    logs: [],
    error: null
  });
  const [trainPolling, setTrainPolling] = useState(false);

  const pollTrainingStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/train/status`);
      if (res.ok) {
        const data = await res.json();
        setTrainingInfo(data);
        if (data.is_training) {
          setTrainPolling(true);
        } else {
          setTrainPolling(false);
        }
      }
    } catch (e) {
      console.error(e);
    }
  };

  // Status Check & VCF Listing
  const checkStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/status`);
      if (res.ok) {
        const data = await res.json();
        setRefStatus(data);
        setConnected(true);
      } else {
        setConnected(false);
      }
    } catch {
      setConnected(false);
    }
  };

  const loadVcfList = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/list-vcfs`);
      if (res.ok) {
        const data = await res.json();
        setVcfList(data);
      }
    } catch (e) {
      console.error("Failed to fetch VCF files", e);
    }
  };

  const startTraining = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(trainConfig)
      });
      if (res.ok) {
        setTrainPolling(true);
      } else {
        const err = await res.json();
        alert(`Error: ${err.detail}`);
      }
    } catch (e) {
      alert("Failed to connect to backend server!");
    }
  };

  useEffect(() => {
    setMounted(true);
    checkStatus();
    loadVcfList();
    pollTrainingStatus();
  }, []);

  useEffect(() => {
    const interval = setInterval(() => {
      checkStatus();
      if (!trainPolling) {
        pollTrainingStatus();
      }
    }, 5000);
    return () => clearInterval(interval);
  }, [trainPolling]);

  useEffect(() => {
    let interval: any;
    if (trainPolling) {
      interval = setInterval(pollTrainingStatus, 1500);
    }
    return () => clearInterval(interval);
  }, [trainPolling]);

  // Scroll logs window container only
  useEffect(() => {
    if (logsContainerRef.current) {
      logsContainerRef.current.scrollTop = logsContainerRef.current.scrollHeight;
    }
  }, [trainingInfo.logs]);

  // -------------------------------------------------------------
  // TAB 2: PATIENT ANALYSIS STATE
  // -------------------------------------------------------------
  const [selectedPatientVcf, setSelectedPatientVcf] = useState("");
  const [uploadedPatientVcf, setUploadedPatientVcf] = useState<File | null>(null);
  const [patientResult, setPatientResult] = useState<any>(null);
  const [patientLoading, setPatientLoading] = useState(false);

  const handlePatientAnalysis = async () => {
    setPatientLoading(true);
    setPatientResult(null);
    const formData = new FormData();
    if (uploadedPatientVcf) {
      formData.append("uploaded_vcf", uploadedPatientVcf);
    } else if (selectedPatientVcf) {
      formData.append("selected_vcf", selectedPatientVcf);
    } else {
      alert("Please select or upload a patient VCF file!");
      setPatientLoading(false);
      return;
    }

    try {
      const res = await fetch(`${API_BASE}/api/analyze-patient`, {
        method: "POST",
        body: formData
      });
      if (res.ok) {
        const data = await res.json();
        setPatientResult(data);
      } else {
        const err = await res.json();
        alert(`Analysis Error: ${err.detail}`);
      }
    } catch (e) {
      alert("Failed to connect to genomic analysis API!");
    } finally {
      setPatientLoading(false);
    }
  };

  // -------------------------------------------------------------
  // TAB 3: OFFSPRING SIMULATION STATE
  // -------------------------------------------------------------
  const [fatherVcf, setFatherVcf] = useState("");
  const [motherVcf, setMotherVcf] = useState("");
  const [numSimulations, setNumSimulations] = useState(200);
  const [offspringResult, setOffspringResult] = useState<any>(null);
  const [offspringLoading, setOffspringLoading] = useState(false);

  const handleOffspringSimulation = async () => {
    if (!fatherVcf || !motherVcf) {
      alert("Please select VCF genotypes for both Father and Mother!");
      return;
    }
    setOffspringLoading(true);
    setOffspringResult(null);
    try {
      const res = await fetch(`${API_BASE}/api/simulate-offspring`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          father_vcf: fatherVcf,
          mother_vcf: motherVcf,
          num_simulations: numSimulations
        })
      });
      if (res.ok) {
        const data = await res.json();
        setOffspringResult(data);
      } else {
        const err = await res.json();
        alert(`Simulation Error: ${err.detail}`);
      }
    } catch (e) {
      alert("Failed to connect to offspring simulation API!");
    } finally {
      setOffspringLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen bg-[#080b0f] bg-hud-grid text-slate-100">
      {/* SIDEBAR NAVIGATION */}
      <aside className="w-80 bg-[#0c0f14] border-r border-[#9eff00]/10 flex flex-col justify-between p-6">
        <div>
          <div className="flex flex-col gap-2 mb-8 px-2 border-b border-[#9eff00]/10 pb-6">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-[#9eff00]/10 rounded border border-[#9eff00]/30 text-[#9eff00]">
                <Dna className="w-6 h-6" />
              </div>
              <div>
                <h1 className="font-mono-hud font-bold text-xl tracking-wider text-[#9eff00]">
                  GENEXPRESSION
                </h1>
                <span className="text-[10px] font-mono-hud text-slate-500 block tracking-widest">// SECURE HUD</span>
              </div>
            </div>
            <div className="mt-4 font-mono-hud text-[9px] text-slate-600 flex justify-between">
              <span>LOC: GRID_REF_2026</span>
              <span>VERSION: 4.2.0_MENDEL</span>
            </div>
          </div>

          <nav className="space-y-2">
            {[
              { id: "dashboard", label: "OVERVIEW DASHBOARD", icon: Database },
              { id: "training", label: "CNN-BILSTM TRAINING", icon: Cpu },
              { id: "patient", label: "CLINICAL DIAGNOSTICS", icon: FileText },
              { id: "offspring", label: "OFFSPRING SCREENING", icon: Users }
            ].map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`w-full flex items-center justify-between px-4 py-3 text-left font-mono-hud text-xs tracking-wider transition-all border ${
                    active 
                      ? "bg-[#9eff00]/15 border-[#9eff00] text-[#9eff00] shadow-[0_0_15px_rgba(158,255,0,0.1)]" 
                      : "bg-[#121820]/40 border-transparent text-slate-400 hover:text-slate-200 hover:border-slate-800"
                  }`}
                >
                  <div className="flex items-center gap-3">
                    <Icon className="w-4 h-4" />
                    <span>{tab.label}</span>
                  </div>
                  {active && <span className="w-1.5 h-1.5 bg-[#9eff00] rounded-full"></span>}
                </button>
              );
            })}
          </nav>
        </div>

        {/* CONNECTION STATUS */}
        <div className="p-4 bg-[#121820] border border-[#9eff00]/10 rounded-lg relative overflow-hidden">
          <div className="absolute top-0 right-0 w-24 h-[1px] bg-gradient-to-l from-[#9eff00] to-transparent"></div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-[10px] font-mono-hud text-slate-500 tracking-wider">GATEWAY COMMS</span>
            <div className="flex items-center gap-1.5">
              <span className={`w-1.5 h-1.5 rounded-full dot-pulsing ${connected ? "bg-emerald-500" : "bg-rose-500"}`}></span>
              <span className={`font-mono-hud text-[10px] font-bold px-2 py-0.5 rounded border ${
                connected 
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400 animate-pulse" 
                  : "bg-rose-500/10 border-rose-500/30 text-rose-400"
              }`}>
                {connected ? "[ ONLINE ]" : "[ OFFLINE ]"}
              </span>
            </div>
          </div>
          <div className="font-mono-hud text-[9px] text-slate-400 flex items-center justify-between">
            <span>ADDRESS:</span>
            <span>{API_BASE}</span>
          </div>
        </div>
      </aside>

      {/* MAIN CONTAINER */}
      <main className="flex-1 flex flex-col min-w-0 p-8 overflow-y-auto">
        
        {/* HEADER BAR */}
        <header className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-8 pb-6 border-b border-[#9eff00]/10">
          <div>
            <div className="font-mono-hud text-xs text-[#9eff00] tracking-widest mb-1">
              {`// COMMS // CHANNEL_${activeTab.toUpperCase()}`}
            </div>
            <h2 className="text-3xl font-extrabold tracking-widest text-white uppercase font-mono-hud">
              {activeTab === "dashboard" && "OVERVIEW DASHBOARD"}
              {activeTab === "training" && "CNN-BILSTM-ATTN TRAINING"}
              {activeTab === "patient" && "PATIENT GENOMIC ANALYSIS"}
              {activeTab === "offspring" && "OFFSPRING SIMULATION & SCREENING"}
            </h2>
          </div>
          <div className="flex items-center gap-4">
            <DnaSequencerSimulator speed={trainPolling ? 50 : 150} />
            <button 
              onClick={() => { checkStatus(); loadVcfList(); }}
              className="flex items-center gap-2 px-4 py-2 text-xs font-mono-hud text-slate-400 hover:text-white border border-slate-800 hover:border-[#9eff00]/40 bg-[#121820]/60 transition-all hover:scale-[1.02] active:scale-[0.98]"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${trainPolling ? "animate-spin" : ""}`} />
              REFRESH
            </button>
          </div>
        </header>

        {/* -------------------------------------------------------------
            TAB: DASHBOARD
            ------------------------------------------------------------- */}
        {activeTab === "dashboard" && (
          <div className="space-y-8 animate-slide-up">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {/* FASTA FILE CARD */}
              <div className="hud-panel p-6">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <div className="flex justify-between items-start mb-4">
                  <div className="text-[#9eff00]">
                    <Database className="w-6 h-6" />
                  </div>
                  <span className={`text-[10px] font-mono-hud px-2 py-0.5 rounded border ${
                    refStatus?.fasta_exists ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400" : "bg-amber-500/10 border-amber-500/30 text-amber-400"
                  }`}>
                    {refStatus?.fasta_exists ? "[ FASTA_FOUND ]" : "[ FASTA_MISSING ]"}
                  </span>
                </div>
                <h3 className="text-slate-400 text-xs font-mono-hud tracking-widest uppercase">GENOME REFERENCING</h3>
                <p className="text-white font-bold text-sm font-mono-hud mt-1 truncate">
                  {refStatus?.fasta_exists ? "Homo_sapiens.GRCh38.fa" : "N/A"}
                </p>
              </div>

              {/* MODEL WEIGHTS CARD */}
              <div className="hud-panel p-6">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <div className="flex justify-between items-start mb-4">
                  <div className="text-[#38bdf8]">
                    <Cpu className="w-6 h-6" />
                  </div>
                  <span className={`text-[10px] font-mono-hud px-2 py-0.5 rounded border ${
                    refStatus?.weights_exists ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400" : "bg-rose-500/10 border-rose-500/30 text-rose-400"
                  }`}>
                    {refStatus?.weights_exists ? "[ PTH_LOADED ]" : "[ PTH_EMPTY ]"}
                  </span>
                </div>
                <h3 className="text-slate-400 text-xs font-mono-hud tracking-widest uppercase">MODEL WEIGHTS</h3>
                <p className="text-white font-bold text-sm font-mono-hud mt-1 truncate">
                  {refStatus?.weights_exists ? "best_model.pth" : "TRAINING REQUIRED"}
                </p>
              </div>

              {/* CLINVAR DATABASE CARD */}
              <div className="hud-panel p-6">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <div className="flex justify-between items-start mb-4">
                  <div className="text-[#eab308]">
                    <Layers className="w-6 h-6" />
                  </div>
                  <span className={`text-[10px] font-mono-hud px-2 py-0.5 rounded border ${
                    refStatus?.clinvar_exists ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400" : "bg-rose-500/10 border-rose-500/30 text-rose-400"
                  }`}>
                    {refStatus?.clinvar_exists ? "[ CLINVAR_OK ]" : "[ CLINVAR_MISSING ]"}
                  </span>
                </div>
                <h3 className="text-slate-400 text-xs font-mono-hud tracking-widest uppercase">SQL CLINVAR REF</h3>
                <p className="text-white font-bold text-sm font-mono-hud mt-1 truncate">
                  {refStatus?.clinvar_exists ? "clinvar.db" : "SQLITE DISCONNECTED"}
                </p>
              </div>
            </div>

            {/* PIPELINE OVERVIEW & ENVIRONMENT */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* PIPELINE STEPS */}
              <div className="hud-panel p-6 lg:col-span-2 space-y-4">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">
                  HYBRID GENOMIC PROTOCOL // PIPELINE FLOW
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                  {[
                    { step: "01 // INPUT", title: "VCF INGESTION", desc: "Ingest client exome variants in standard VCF format." },
                    { step: "02 // CLINVAR", title: "SQL CLINVAR MATCH", desc: "Direct query match against local ClinVar SQLite pathological catalog." },
                    { step: "03 // NEURAL", title: "AI VES SCORING", desc: "CNN-BiLSTM-Attention inference on novel variants for expression loss." },
                    { step: "04 // OUTCOME", title: "MENDELIAN CROSS", desc: "Cross-hybridization of parental alleles and pharmacogenomics analysis." }
                  ].map((item, idx) => (
                    <div key={idx} className="bg-[#080b0f] p-4 border border-slate-800 relative hover:border-[#9eff00]/30 transition-all">
                      <span className="text-[#9eff00] font-mono-hud font-bold text-[10px] block mb-1">{item.step}</span>
                      <h4 className="text-white font-mono-hud font-bold text-[10px] mb-1 uppercase tracking-wider">{item.title}</h4>
                      <p className="text-slate-400 text-[10px] leading-relaxed">{item.desc}</p>
                    </div>
                  ))}
                </div>
              </div>

              {/* ENVIRONMENT INFO */}
              <div className="hud-panel p-6 relative overflow-hidden flex flex-col justify-between">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">SYSTEM ENVIRONMENT</h3>
                <div className="space-y-4 font-mono-hud text-xs">
                  <div className="flex justify-between border-b border-slate-800 pb-1.5">
                    <span className="text-slate-500">GATEWAY ENDPOINT</span>
                    <span className="text-emerald-400 font-bold">{API_BASE}</span>
                  </div>
                  <div className="flex justify-between border-b border-slate-800 pb-1.5">
                    <span className="text-slate-500">ACCELERATION COMMS</span>
                    <span className="text-emerald-400 font-bold">CUDA / GPU ACTIVE</span>
                  </div>
                  <div className="flex justify-between border-b border-slate-800 pb-1.5">
                    <span className="text-slate-500">MUTATION FILTER SPEED</span>
                    <span className="text-[#9eff00] font-bold">~14,250 SEQ/S</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">REF ASSEMBLY</span>
                    <span className="text-sky-400 font-bold">GRCh38.p14</span>
                  </div>
                </div>
              </div>
            </div>

            {/* NEURAL NETWORK DESIGN SCHEMATIC */}
            <div className="hud-panel p-6">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">
                CNN-BILSTM-ATTN ARCHITECTURE DIAGNOSTICS
              </h3>
              <NeuralTopologyMap />
              <div className="mt-4">
                <SystemTelemetryWidget />
              </div>
            </div>
          </div>
        )}

        {/* -------------------------------------------------------------
            TAB: TRAINING
            ------------------------------------------------------------- */}
        {activeTab === "training" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 animate-slide-up">
            {/* TRAINING CONFIG */}
            <div className={`hud-panel p-6 h-fit relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">TRAINING PARAMS</h3>
              <div className="space-y-4 font-mono-hud">
                <div>
                  <label className="text-[10px] text-slate-500 block mb-1">NUM_EPOCHS</label>
                  <input 
                    type="number" 
                    value={trainConfig.epochs} 
                    onChange={e => setTrainConfig({...trainConfig, epochs: parseInt(e.target.value)})}
                    className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]" 
                  />
                </div>
                <div>
                  <label className="text-[10px] text-slate-500 block mb-1">BATCH_SIZE</label>
                  <input 
                    type="number" 
                    value={trainConfig.batch_size} 
                    onChange={e => setTrainConfig({...trainConfig, batch_size: parseInt(e.target.value)})}
                    className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]" 
                  />
                </div>
                <div>
                  <label className="text-[10px] text-slate-500 block mb-1">MAX_TRAIN_SAMPLES</label>
                  <input 
                    type="number" 
                    value={trainConfig.max_train_samples} 
                    onChange={e => setTrainConfig({...trainConfig, max_train_samples: parseInt(e.target.value)})}
                    className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]" 
                  />
                </div>
                <div>
                  <label className="text-[10px] text-slate-500 block mb-1">MAX_VAL_SAMPLES</label>
                  <input 
                    type="number" 
                    value={trainConfig.max_val_samples} 
                    onChange={e => setTrainConfig({...trainConfig, max_val_samples: parseInt(e.target.value)})}
                    className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#9eff00]" 
                  />
                </div>

                <button 
                  onClick={startTraining}
                  disabled={trainingInfo.is_training}
                  className="w-full mt-4 flex items-center justify-center gap-2 bg-[#9eff00] text-black font-mono-hud font-bold py-2.5 rounded text-xs hover:bg-[#aef010] disabled:bg-slate-800 disabled:text-slate-500 transition-all hover:scale-[1.02] active:scale-[0.98]"
                >
                  <Play className="w-4 h-4" />
                  {trainingInfo.is_training ? "RUNNING_TRAINING..." : "EXECUTE_TRAINING"}
                </button>

                <div className="pt-4 border-t border-slate-900">
                  <TrainingHeartbeatTelemetry 
                    isTraining={trainingInfo.is_training} 
                    batchMetrics={trainingInfo.batch_metrics} 
                  />
                </div>
              </div>
            </div>

            {/* CHARTS & LOGS PANEL */}
            <div className="lg:col-span-2 space-y-6">
              {/* SPLIT TELEMETRY CHARTS */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* LOSS CHART */}
                <div className={`hud-panel p-6 relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
                  <span className="corner-bl"></span>
                  <span className="corner-br"></span>
                  <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">LOSS TELEMETRY</h3>
                  {mounted && trainingInfo.history.length > 0 ? (
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={trainingInfo.history}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="epoch" stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                          <YAxis stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                          <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                          <Legend wrapperStyle={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                          <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#3b82f6" activeDot={{ r: 8 }} />
                          <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f43f5e" />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="h-60 flex flex-col items-center justify-center border border-dashed border-slate-800 rounded bg-slate-950/20">
                      <Activity className="w-8 h-8 text-slate-600 mb-2" />
                      <p className="text-slate-500 font-mono-hud text-xs">[ LOSS_PENDING ]</p>
                    </div>
                  )}
                </div>

                {/* CORRELATION CHART */}
                <div className={`hud-panel p-6 relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
                  <span className="corner-bl"></span>
                  <span className="corner-br"></span>
                  <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">CORRELATION TELEMETRY</h3>
                  {mounted && trainingInfo.history.length > 0 ? (
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={trainingInfo.history}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                          <XAxis dataKey="epoch" stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                          <YAxis domain={[-0.2, 1.0]} stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                          <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                          <Legend wrapperStyle={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                          <Line type="monotone" dataKey="pearson_r" name="Pearson r" stroke="#9eff00" activeDot={{ r: 8 }} />
                          <Line type="monotone" dataKey="spearman_rho" name="Spearman rho" stroke="#38bdf8" />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="h-60 flex flex-col items-center justify-center border border-dashed border-slate-800 rounded bg-slate-950/20">
                      <Activity className="w-8 h-8 text-slate-600 mb-2" />
                      <p className="text-slate-500 font-mono-hud text-xs">[ CORR_PENDING ]</p>
                    </div>
                  )}
                </div>
              </div>

              {/* SCATTER PLOT */}
              <div className={`hud-panel p-6 relative overflow-hidden ${trainingInfo.is_training ? "glow-active" : ""}`}>
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">VALIDATION PREDICTIONS VS TARGETS SCATTER</h3>
                {mounted && trainingInfo.scatter_data && trainingInfo.scatter_data.length > 0 ? (
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 10 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" dataKey="x" name="Predicted" domain={['auto', 'auto']} stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} label={{ value: 'Predicted log10(MAF)', position: 'insideBottom', offset: -5, fill: '#64748b', fontSize: 10 }} />
                        <YAxis type="number" dataKey="y" name="Target" domain={['auto', 'auto']} stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} label={{ value: 'Actual log10(MAF)', angle: -90, position: 'insideLeft', offset: 10, fill: '#64748b', fontSize: 10 }} />
                        <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                        <Scatter name="Validation Samples" data={trainingInfo.scatter_data} fill="#9eff00" />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="h-64 flex flex-col items-center justify-center border border-dashed border-slate-800 rounded bg-slate-950/20">
                    <Activity className="w-8 h-8 text-slate-600 mb-2" />
                    <p className="text-slate-500 font-mono-hud text-xs">[ SCATTER_PENDING // EXECUTE TRAINING FIRST ]</p>
                  </div>
                )}
              </div>

              {/* LOGS TERMINAL */}
              <div className="hud-panel p-6 bg-black/40">
                <span className="corner-bl"></span>
                <span className="corner-br"></span>
                <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">TERMINAL LOG</h3>
                <div 
                  ref={logsContainerRef}
                  className="h-44 overflow-y-auto font-mono-hud text-[11px] text-emerald-400 space-y-1.5 p-4 rounded border border-slate-800 bg-[#080b0f]/80"
                >
                  {trainingInfo.logs.map((log: string, idx: number) => (
                    <div key={idx}>{`> ${log}`}</div>
                  ))}
                  {trainingInfo.is_training && <div className="animate-pulse">{"Executing model batches..."}</div>}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* -------------------------------------------------------------
            TAB: PATIENT DIAGNOSIS
            ------------------------------------------------------------- */}
        {activeTab === "patient" && (
          <div className="space-y-6 animate-slide-up">
            {/* VCF SELECTOR */}
            <div className="hud-panel p-6 flex flex-col md:flex-row md:items-end gap-6">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <div className="flex-1">
                <label className="text-[10px] font-mono-hud text-slate-500 block mb-1">SELECT INTERNAL VCF DATA</label>
                <select 
                  value={selectedPatientVcf}
                  onChange={e => { setSelectedPatientVcf(e.target.value); setUploadedPatientVcf(null); }}
                  className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2.5 text-xs text-slate-100 font-mono-hud focus:outline-none focus:border-[#9eff00]"
                >
                  <option value="">-- SELECT DATASET --</option>
                  {vcfList.map(name => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
              </div>

              <div className="flex-1 font-mono-hud">
                <label className="text-[10px] text-slate-500 block mb-1">UPLOAD EXTERNAL EXOME FILE</label>
                <div className="relative border border-dashed border-slate-800 rounded px-3 py-2 bg-[#080b0f] hover:border-[#9eff00]/40 transition-all flex items-center gap-2 cursor-pointer">
                  <Upload className="w-4 h-4 text-[#9eff00]" />
                  <input 
                    type="file" 
                    accept=".vcf" 
                    onChange={e => {
                      if (e.target.files && e.target.files[0]) {
                        setUploadedPatientVcf(e.target.files[0]);
                        setSelectedPatientVcf("");
                      }
                    }}
                    className="absolute inset-0 opacity-0 cursor-pointer w-full h-full" 
                  />
                  <span className="text-xs text-slate-300 truncate">
                    {uploadedPatientVcf ? uploadedPatientVcf.name : "LOAD .VCF FILE"}
                  </span>
                </div>
              </div>

              <button 
                onClick={handlePatientAnalysis}
                disabled={patientLoading}
                className="w-full md:w-auto px-6 py-2.5 bg-[#9eff00] text-black font-mono-hud font-bold rounded text-xs transition-all hover:bg-[#aef010]"
              >
                {patientLoading ? "RUNNING_ANALYSIS..." : "ENGAGE_DIAGNOSTICS"}
              </button>
            </div>

            {/* RESULTS METRICS & TABLES */}
            {patientResult && (
              <div className="space-y-6">
                {/* CONCLUSION BOX */}
                <div className={`p-4 border flex items-center justify-between relative overflow-hidden ${
                  patientResult.conclusion === "High Risk" 
                    ? "bg-rose-500/10 border-rose-500/30 text-rose-400 animate-flicker" 
                    : patientResult.conclusion === "Moderate Risk" 
                      ? "bg-amber-500/10 border-amber-500/30 text-amber-400" 
                      : "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                }`}>
                  <div className="flex items-center gap-3">
                    <ShieldAlert className="w-5 h-5" />
                    <div>
                      <h4 className="font-mono-hud font-bold text-xs uppercase tracking-wider">DIAGNOSTIC OUTCOME SUMMARY</h4>
                      <p className="text-[11px] text-slate-400 mt-1 font-mono-hud">
                        {patientResult.conclusion === "High Risk" && "[ WARNING ] High risk of hereditary/oncogenic clinical complications. Immediate review needed."}
                        {patientResult.conclusion === "Moderate Risk" && "[ CAUTION ] VUS mutations detected. Recommend secondary screening."}
                        {patientResult.conclusion === "Low Risk" && "[ SECURE ] Low risk profile detected. Baseline variants normal."}
                      </p>
                    </div>
                  </div>
                  <span className="text-xs font-mono-hud font-extrabold uppercase tracking-widest px-3 py-1 rounded bg-black/40 border border-current">
                    {patientResult.conclusion}
                  </span>
                </div>

                {/* METRICS */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
                  {[
                    { label: "ONCOLOGIC PRS SCORE", val: patientResult.prs_score.toFixed(6) },
                    { label: "CANCER DRIVER HITS", val: patientResult.driver_hits },
                    { label: "CLINVAR PATHOLOGICAL HITS", val: patientResult.pathogenic_count },
                    { label: "VUS MUTATION COUNT", val: patientResult.vus_count }
                  ].map((m, idx) => (
                    <div key={idx} className="hud-panel p-5 text-center">
                      <span className="corner-bl"></span>
                      <span className="corner-br"></span>
                      <span className="text-[10px] font-mono-hud text-slate-500 uppercase tracking-widest block">{m.label}</span>
                      <span className="text-white font-mono-hud font-extrabold text-xl block mt-1">{m.val}</span>
                    </div>
                  ))}
                </div>

                {/* TABLES */}
                <div className="space-y-6">
                  {/* CANCER PANEL */}
                  <div className="hud-panel p-6">
                    <span className="corner-bl"></span>
                    <span className="corner-br"></span>
                    <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">
                      SECTION 1: ONCOGENE PROFILE (CANCER PANEL)
                    </h3>
                    {patientResult.variants.filter((v: any) => v.is_driver).length === 0 ? (
                      <p className="text-slate-500 font-mono-hud text-xs py-4">[ NO COMPROMISING VARIANTS LOCATED ]</p>
                    ) : (
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs font-mono-hud border-collapse">
                          <thead>
                            <tr className="border-b border-slate-800 text-slate-500">
                              <th className="py-2.5 font-bold tracking-wider">GENE</th>
                              <th className="py-2.5 font-bold tracking-wider">CHROM:POS</th>
                              <th className="py-2.5 font-bold tracking-wider">MUTATION</th>
                              <th className="py-2.5 font-bold tracking-wider">VES_SCORE</th>
                              <th className="py-2.5 font-bold tracking-wider">MAF</th>
                              <th className="py-2.5 font-bold tracking-wider">CLASSIFICATION</th>
                              <th className="py-2.5 font-bold tracking-wider">ANNOTATION</th>
                            </tr>
                          </thead>
                          <tbody>
                            {patientResult.variants.filter((v: any) => v.is_driver).map((v: any, idx: number) => (
                              <tr key={idx} className="border-b border-slate-800/40 hover:bg-[#121820]/40">
                                <td className="py-3 font-bold text-[#9eff00]">{v.gene}</td>
                                <td className="py-3 text-slate-400">{`${v.chrom}:${v.pos}`}</td>
                                <td className="py-3 text-white">{v.mutation}</td>
                                <td className={`py-3 font-bold ${v.ves >= 0.05 ? "text-rose-400" : "text-slate-300"}`}>{v.ves.toFixed(6)}</td>
                                <td className="py-3 text-slate-400">{v.maf.toFixed(6)}</td>
                                <td className="py-3">
                                  <span className={`px-2 py-0.5 rounded border text-[9px] font-bold ${
                                    v.classification.includes("gây bệnh") || v.classification.includes("Pathogenic")
                                      ? "bg-rose-500/10 border-rose-500/30 text-rose-400"
                                      : "bg-slate-800 border-slate-700 text-slate-400"
                                  }`}>
                                    {v.classification}
                                  </span>
                                </td>
                                <td className="py-3 text-slate-500 max-w-xs truncate">{v.description}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  {/* CLINVAR PATHOGENIC */}
                  <div className="hud-panel p-6">
                    <span className="corner-bl"></span>
                    <span className="corner-br"></span>
                    <h3 className="text-xs font-mono-hud font-bold text-white tracking-widest uppercase mb-4">
                      SECTION 2: CLINVAR PATHOLOGY REF
                    </h3>
                    {patientResult.variants.filter((v: any) => !v.is_driver).length === 0 ? (
                      <p className="text-slate-500 font-mono-hud text-xs py-4">[ NO CLINVAR MATCHES ]</p>
                    ) : (
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs font-mono-hud border-collapse">
                          <thead>
                            <tr className="border-b border-slate-800 text-slate-500">
                              <th className="py-2.5 font-bold tracking-wider">GENE</th>
                              <th className="py-2.5 font-bold tracking-wider">CHROM:POS</th>
                              <th className="py-2.5 font-bold tracking-wider">MUTATION</th>
                              <th className="py-2.5 font-bold tracking-wider">VES_SCORE</th>
                              <th className="py-2.5 font-bold tracking-wider">MAF</th>
                              <th className="py-2.5 font-bold tracking-wider">CLASSIFICATION</th>
                              <th className="py-2.5 font-bold tracking-wider">PATHOLOGY LINK</th>
                            </tr>
                          </thead>
                          <tbody>
                            {patientResult.variants.filter((v: any) => !v.is_driver).map((v: any, idx: number) => (
                              <tr key={idx} className="border-b border-slate-800/40 hover:bg-[#121820]/40">
                                <td className="py-3 font-bold text-sky-400">{v.gene}</td>
                                <td className="py-3 text-slate-400">{`${v.chrom}:${v.pos}`}</td>
                                <td className="py-3 text-white">{v.mutation}</td>
                                <td className="py-3 text-slate-300">{v.ves.toFixed(6)}</td>
                                <td className="py-3 text-slate-400">{v.maf.toFixed(6)}</td>
                                <td className="py-3">
                                  <span className="px-2 py-0.5 rounded border bg-rose-500/10 border-rose-500/30 text-rose-400">
                                    {v.classification}
                                  </span>
                                </td>
                                <td className="py-3 text-slate-200 font-bold">{v.description.replace("Liên kết bệnh lý: ", "")}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* -------------------------------------------------------------
            TAB: OFFSPRING SCREENING
            ------------------------------------------------------------- */}
        {activeTab === "offspring" && (
          <div className="space-y-6 animate-slide-up">
            {/* PARENT SELECTORS */}
            <div className="hud-panel p-6 grid grid-cols-1 md:grid-cols-4 gap-6 items-end">
              <span className="corner-bl"></span>
              <span className="corner-br"></span>
              <div>
                <label className="text-[10px] font-mono-hud text-slate-500 block mb-1">PATERNAL GENOTYPE (FATHER)</label>
                <select 
                  value={fatherVcf}
                  onChange={e => setFatherVcf(e.target.value)}
                  className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2.5 text-xs text-slate-100 font-mono-hud focus:outline-none focus:border-[#9eff00]"
                >
                  <option value="">-- SELECT --</option>
                  {vcfList.map(name => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-[10px] font-mono-hud text-slate-500 block mb-1">MATERNAL GENOTYPE (MOTHER)</label>
                <select 
                  value={motherVcf}
                  onChange={e => setMotherVcf(e.target.value)}
                  className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2.5 text-xs text-slate-100 font-mono-hud focus:outline-none focus:border-[#9eff00]"
                >
                  <option value="">-- SELECT --</option>
                  {vcfList.map(name => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-[10px] font-mono-hud text-slate-500 block mb-1">MONTE CARLO RUNS</label>
                <input 
                  type="number" 
                  value={numSimulations}
                  onChange={e => setNumSimulations(parseInt(e.target.value))}
                  className="w-full bg-[#080b0f] border border-slate-800 rounded px-3 py-2 text-xs text-slate-100 font-mono-hud focus:outline-none focus:border-[#9eff00]"
                />
              </div>

              <button 
                onClick={handleOffspringSimulation}
                disabled={offspringLoading}
                className="w-full px-6 py-2.5 bg-[#9eff00] text-black font-mono-hud font-bold rounded text-xs transition-all hover:bg-[#aef010]"
              >
                {offspringLoading ? "RUNNING_SIMULATION..." : "ENGAGE_PROJECTION"}
              </button>
            </div>

            {/* RESULTS REPORT */}
            {offspringResult && (
              <div className="space-y-8">
                {/* SECTION 1: SEX RATIO & SURVIVAL */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* STATS */}
                  <div className="hud-panel p-6 flex flex-col justify-between">
                    <span className="corner-bl"></span>
                    <span className="corner-br"></span>
                    <h3 className="text-white font-mono-hud font-bold text-xs mb-4 uppercase tracking-wider">SECTION 1: ALIVE & VIABILITY RATIO</h3>
                    <div className="space-y-4 font-mono-hud text-xs">
                      <div className="flex justify-between items-center pb-2 border-b border-slate-800">
                        <span className="text-slate-500">TOTAL VIABLE EMBRYOS</span>
                        <span className="text-white font-bold">{`${offspringResult.total_viable} / ${offspringResult.total_simulations}`}</span>
                      </div>
                      <div className="flex justify-between items-center pb-2 border-b border-slate-800">
                        <span className="text-slate-500">MALE XY SURVIVAL RATE</span>
                        <span className="text-[#9eff00] font-bold">
                          {`${((offspringResult.males_viable / Math.max(1, offspringResult.total_viable)) * 100).toFixed(1)}%`}
                        </span>
                      </div>
                      <div className="flex justify-between items-center">
                        <span className="text-slate-500">FEMALE XX SURVIVAL RATE</span>
                        <span className="text-[#38bdf8] font-bold">
                          {`${((offspringResult.females_viable / Math.max(1, offspringResult.total_viable)) * 100).toFixed(1)}%`}
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* CHART */}
                  <div className="lg:col-span-2 hud-panel p-6">
                    <span className="corner-bl"></span>
                    <span className="corner-br"></span>
                    <h3 className="text-white font-mono-hud font-bold text-xs mb-4 uppercase tracking-wider">SEX DISTRIBUTION</h3>
                    {mounted && (
                      <div className="h-44">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={[
                            { sex: "MALE (XY)", value: offspringResult.males_viable, fill: "#9eff00" },
                            { sex: "FEMALE (XX)", value: offspringResult.females_viable, fill: "#38bdf8" }
                          ]}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="sex" stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                            <YAxis stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                            <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                            <Bar dataKey="value" name="VIABLE_EMBRYOS">
                              <Cell fill="#9eff00" />
                              <Cell fill="#38bdf8" />
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                  </div>
                </div>

                {/* X-LINKED LETHALITY WARNING WITH HAZARD STRIPING */}
                {offspringResult.death_events.length > 0 && (
                  <div className="border border-amber-500/30 bg-[#0c0f14] flex overflow-hidden">
                    <div className="w-3 hazard-stripes"></div>
                    <div className="p-4 flex-1">
                      <div className="flex items-center gap-2 text-amber-400 mb-1">
                        <AlertTriangle className="w-5 h-5 flex-shrink-0" />
                        <h4 className="font-mono-hud font-bold text-xs uppercase tracking-wider">CRITICAL X-LINKED LETHAL EVENT</h4>
                      </div>
                      <p className="text-[11px] font-mono-hud text-slate-300 mt-1">
                        {`Detected ${offspringResult.death_events.length} male lethal events in hemizygous X chromosome inherited from carrier mother (G6PD/DMD deficiency).`}
                      </p>
                      <p className="text-[10px] text-slate-500 mt-2 font-mono-hud">{`GENOTYPE DETAILS: ${offspringResult.death_events[0]}`}</p>
                    </div>
                  </div>
                )}

                {/* SECTION 2: CANCER PRS */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  <div className="hud-panel p-6 flex flex-col justify-between">
                    <span className="corner-bl"></span>
                    <span className="corner-br"></span>
                    <div>
                      <h3 className="text-white font-mono-hud font-bold text-xs mb-4 uppercase tracking-wider">SECTION 2: PRS PROJECTIONS</h3>
                      <div className="flex justify-between items-center pb-2 font-mono-hud text-xs">
                        <span className="text-slate-500">MEAN ACCUMULATED PRS</span>
                        <span className="text-white font-bold">{offspringResult.avg_prs_score.toFixed(6)}</span>
                      </div>
                    </div>
                    <div className={`p-4 border font-mono-hud text-xs font-bold text-center tracking-widest ${
                      offspringResult.avg_prs_score >= 0.1 
                        ? "bg-rose-500/10 border-rose-500/30 text-rose-400" 
                        : offspringResult.avg_prs_score >= 0.05 
                          ? "bg-amber-500/10 border-amber-500/30 text-amber-400" 
                          : "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                    }`}>
                      {offspringResult.avg_prs_score >= 0.1 && "[ HIGH ONCOGENIC THREAT ]"}
                      {offspringResult.avg_prs_score >= 0.05 && "[ MODERATE PRS RISK ]"}
                      {offspringResult.avg_prs_score < 0.05 && "[ LOW SECURE PROFILE ]"}
                    </div>
                  </div>

                  <div className="lg:col-span-2 hud-panel p-6">
                    <span className="corner-bl"></span>
                    <span className="corner-br"></span>
                    <h3 className="text-white font-mono-hud font-bold text-xs mb-4 uppercase tracking-wider">ONCOGENIC PRS BY LOCUS</h3>
                    {mounted && (
                      <div className="h-44">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={Object.entries(offspringResult.avg_gene_prs).map(([name, val]) => ({ name, value: val }))}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="name" stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                            <YAxis stroke="#64748b" style={{ fontSize: 10, fontFamily: 'Share Tech Mono' }} />
                            <Tooltip contentStyle={{ backgroundColor: "#0c0f14", border: "1px solid #9eff00" }} />
                            <Bar dataKey="value" fill="#9eff00" name="VES_SCORE" />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                  </div>
                </div>

                {/* SECTION 3: PHARMACOGENOMICS */}
                <div className="hud-panel p-6">
                  <span className="corner-bl"></span>
                  <span className="corner-br"></span>
                  <h3 className="text-white font-mono-hud font-bold text-xs mb-4 uppercase tracking-wider">SECTION 3: PHARMACOGENOMICS READOUT</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono-hud border-collapse">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-500">
                          <th className="py-2.5 font-bold tracking-wider">GENE</th>
                          <th className="py-2.5 font-bold tracking-wider">PROPOSED PHENOTYPE</th>
                          <th className="py-2.5 font-bold tracking-wider">AFFECTED MEDICATIONS</th>
                          <th className="py-2.5 font-bold tracking-wider">RECOMMENDATION</th>
                        </tr>
                      </thead>
                      <tbody>
                        {offspringResult.pgx_results.map((r: any, idx: number) => (
                          <tr key={idx} className="border-b border-slate-800/40 hover:bg-[#121820]/40">
                            <td className="py-3 font-bold text-[#9eff00]">{r.gene}</td>
                            <td className="py-3 text-white font-bold">{r.phenotype}</td>
                            <td className="py-3 text-slate-400">{r.drugs}</td>
                            <td className="py-3 text-slate-200">{r.recommendation}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* SECTION 4: CLINVAR GENERAL DISEASES */}
                <div className="hud-panel p-6">
                  <span className="corner-bl"></span>
                  <span className="corner-br"></span>
                  <h3 className="text-white font-mono-hud font-bold text-xs mb-4 uppercase tracking-wider">SECTION 4: CLINVAR INHERITED DISORDERS</h3>
                  {offspringResult.clinvar_diseases.length === 0 ? (
                    <p className="text-slate-500 font-mono-hud text-xs py-4">[ NO CLINVAR MATCHES ]</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs font-mono-hud border-collapse">
                        <thead>
                          <tr className="border-b border-slate-800 text-slate-500">
                            <th className="py-2.5 font-bold tracking-wider">DISEASE/SYNDROME</th>
                            <th className="py-2.5 font-bold tracking-wider">GENE</th>
                            <th className="py-2.5 font-bold tracking-wider">MODE</th>
                            <th className="py-2.5 font-bold tracking-wider">% AFFECTED</th>
                            <th className="py-2.5 font-bold tracking-wider">% CARRIER</th>
                          </tr>
                        </thead>
                        <tbody>
                          {offspringResult.clinvar_diseases.map((r: any, idx: number) => (
                            <tr key={idx} className="border-b border-slate-800/40 hover:bg-[#121820]/40">
                              <td className="py-3 font-bold text-sky-400">{r.disease}</td>
                              <td className="py-3 text-slate-400">{r.gene}</td>
                              <td className="py-3 text-slate-400">{r.inheritance}</td>
                              <td className={`py-3 font-bold ${r.pct_affected > 0 ? "text-rose-400" : "text-emerald-400"}`}>{`${r.pct_affected.toFixed(1)}%`}</td>
                              <td className="py-3 text-slate-400">{r.inheritance === "Dominant" ? "-" : `${r.pct_carrier.toFixed(1)}%`}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
