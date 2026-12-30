import { useState, useEffect, useRef } from "react";
import { Database, Cpu, Users, FileText, Dna, RefreshCw } from "lucide-react";
import { API_BASE, DnaSequencerSimulator } from "./components/TelemetryWidgets";
import { DashboardTab } from "./components/DashboardTab";
import { TrainingLabTab } from "./components/TrainingLabTab";
import { PatientTab } from "./components/PatientTab";
import { OffspringTab } from "./components/OffspringTab";

export default function App() {
  const [mounted, setMounted] = useState(false);
  const [activeTab, setActiveTab] = useState("dashboard");
  const [connected, setConnected] = useState(false);
  const [refStatus, setRefStatus] = useState<any>(null);
  const [vcfList, setVcfList] = useState<string[]>([]);
  const logsContainerRef = useRef<HTMLDivElement>(null);

  // TAB 1: MODEL TRAINING STATE
  const [trainConfig, setTrainConfig] = useState({
    model_mode: "nt_lora",
    epochs: 3,
    batch_size: 16,
    max_train_samples: 4000,
    max_val_samples: 1000,
    learning_rate: 0.0003,
    pearson_weight: 0.5,
    weight_decay: 0.01,
    dropout: 0.25,
    lora_r: 8,
    window_size: 510,
  });
  const [showAdvancedTrain, setShowAdvancedTrain] = useState(true);
  const [trainingInfo, setTrainingInfo] = useState<any>({
    is_training: false,
    stop_requested: false,
    model_mode: "nt_lora",
    current_epoch: 0,
    total_epochs: 0,
    current_batch: 0,
    total_batches: 0,
    progress_pct: 0,
    history: [],
    logs: [],
    roc_data: [],
    test_metrics: null,
    error: null,
  });
  const [trainPolling, setTrainPolling] = useState(false);
  const [startingTrain, setStartingTrain] = useState(false);

  // TAB 2: PATIENT ANALYSIS STATE
  const [selectedPatientVcf, setSelectedPatientVcf] = useState("");
  const [uploadedPatientVcf, setUploadedPatientVcf] = useState<File | null>(null);
  const [pathogenicityThreshold, setPathogenicityThreshold] = useState<number>(70);
  const [patientResult, setPatientResult] = useState<any>(null);
  const [selectedXaiVariant, setSelectedXaiVariant] = useState<any>(null);
  const [patientLoading, setPatientLoading] = useState(false);

  // TAB 3: OFFSPRING SIMULATION STATE
  const [fatherVcf, setFatherVcf] = useState("");
  const [motherVcf, setMotherVcf] = useState("");
  const [uploadedFatherVcf, setUploadedFatherVcf] = useState<File | null>(null);
  const [uploadedMotherVcf, setUploadedMotherVcf] = useState<File | null>(null);
  const [numSimulations, setNumSimulations] = useState(200);
  const [offspringResult, setOffspringResult] = useState<any>(null);
  const [offspringLoading, setOffspringLoading] = useState(false);

  const switchTrainMode = (mode: "nt_lora" | "cnn_bilstm") => {
    if (trainingInfo.is_training) return;
    if (mode === "nt_lora") {
      setTrainConfig({
        model_mode: "nt_lora",
        epochs: 3,
        batch_size: 16,
        max_train_samples: 4000,
        max_val_samples: 1000,
        learning_rate: 0.0003,
        pearson_weight: 0.5,
        weight_decay: 0.01,
        dropout: 0.25,
        lora_r: 8,
        window_size: 510,
      });
    } else {
      setTrainConfig({
        model_mode: "cnn_bilstm",
        epochs: 5,
        batch_size: 256,
        max_train_samples: 10000,
        max_val_samples: 2000,
        learning_rate: 0.001,
        pearson_weight: 0.5,
        weight_decay: 0.0001,
        dropout: 0.2,
        lora_r: 8,
        window_size: 101,
      });
    }
  };

  const pollTrainingStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/train/status`);
      if (res.ok) {
        const data = await res.json();
        setTrainingInfo(data);
        setTrainPolling(Boolean(data.is_training));
      }
    } catch (e) {
      console.error(e);
    }
  };

  const checkStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/status`);
      if (res.ok) {
        setRefStatus(await res.json());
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
        setVcfList(await res.json());
      }
    } catch (e) {
      console.error("Failed to fetch VCF files", e);
    }
  };

  const startTraining = async () => {
    if (startingTrain || trainingInfo.is_training) return;
    setStartingTrain(true);
    try {
      const res = await fetch(`${API_BASE}/api/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(trainConfig),
      });
      if (res.ok) {
        setTrainPolling(true);
        await pollTrainingStatus();
      } else {
        const err = await res.json();
        alert(`Error: ${err.detail}`);
      }
    } catch {
      alert("Failed to connect to backend server!");
    } finally {
      setStartingTrain(false);
    }
  };

  const stopTraining = async () => {
    try {
      await fetch(`${API_BASE}/api/train/stop`, { method: "POST" });
      pollTrainingStatus();
    } catch (e) {
      console.error("Failed to request training stop", e);
    }
  };

  const handlePatientAnalysis = async () => {
    setPatientLoading(true);
    setPatientResult(null);
    setSelectedXaiVariant(null);
    const formData = new FormData();
    formData.append("pathogenicity_threshold", pathogenicityThreshold.toString());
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
        body: formData,
      });
      if (res.ok) {
        const data = await res.json();
        setPatientResult(data);
        const firstWithXai = data?.variants?.find((v: any) => v.xai_profile && v.xai_profile.length > 0);
        if (firstWithXai) setSelectedXaiVariant(firstWithXai);
      } else {
        const err = await res.json();
        alert(`Analysis Error: ${err.detail}`);
      }
    } catch {
      alert("Failed to connect to genomic analysis API!");
    } finally {
      setPatientLoading(false);
    }
  };

  const handleOffspringSimulation = async () => {
    if ((!fatherVcf && !uploadedFatherVcf) || (!motherVcf && !uploadedMotherVcf)) {
      alert("Vui lòng chọn hoặc tải lên file VCF cho cả Bố và Mẹ!");
      return;
    }
    setOffspringLoading(true);
    setOffspringResult(null);
    const formData = new FormData();
    formData.append("num_simulations", numSimulations.toString());
    if (uploadedFatherVcf) {
      formData.append("uploaded_father_vcf", uploadedFatherVcf);
    } else if (fatherVcf) {
      formData.append("father_vcf", fatherVcf);
    }
    if (uploadedMotherVcf) {
      formData.append("uploaded_mother_vcf", uploadedMotherVcf);
    } else if (motherVcf) {
      formData.append("mother_vcf", motherVcf);
    }
    try {
      const res = await fetch(`${API_BASE}/api/simulate-offspring`, {
        method: "POST",
        body: formData,
      });
      if (res.ok) {
        setOffspringResult(await res.json());
      } else {
        const err = await res.json();
        alert(`Simulation Error: ${err.detail}`);
      }
    } catch {
      alert("Failed to connect to offspring simulation API!");
    } finally {
      setOffspringLoading(false);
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
      if (!trainPolling) pollTrainingStatus();
    }, 5000);
    return () => clearInterval(interval);
  }, [trainPolling]);

  useEffect(() => {
    let interval: any;
    if (trainPolling) {
      interval = setInterval(pollTrainingStatus, 800);
    }
    return () => clearInterval(interval);
  }, [trainPolling]);

  useEffect(() => {
    if (logsContainerRef.current) {
      logsContainerRef.current.scrollTop = logsContainerRef.current.scrollHeight;
    }
  }, [trainingInfo.logs]);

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
                <h1 className="font-mono-hud font-bold text-xl tracking-wider text-[#9eff00]">ONCOVARIANT</h1>
                <span className="text-[10px] font-mono-hud text-slate-500 block tracking-widest">
                  // CLINICAL GENOMIC AI
                </span>
              </div>
            </div>
            <div className="mt-4 font-mono-hud text-[9px] text-slate-600 flex justify-between">
              <span>ENGINE: NT-V2-50M + LoRA</span>
              <span>VERSION: 2.0.0</span>
            </div>
          </div>

          <nav className="space-y-2">
            {[
              { id: "dashboard", label: "OVERVIEW DASHBOARD", icon: Database },
              { id: "training", label: "AI MODEL TRAINING LAB", icon: Cpu },
              { id: "patient", label: "CLINICAL DIAGNOSTICS", icon: FileText },
              { id: "offspring", label: "OFFSPRING SCREENING", icon: Users },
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
                  {active && <span className="w-1.5 h-1.5 rounded-full bg-[#9eff00]"></span>}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="p-4 bg-[#121820] border border-[#9eff00]/10 rounded-lg relative overflow-hidden">
          <div className="absolute top-0 right-0 w-24 h-[1px] bg-gradient-to-l from-[#9eff00] to-transparent"></div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-[10px] font-mono-hud text-slate-500 tracking-wider">GATEWAY COMMS</span>
            <div className="flex items-center gap-1.5">
              <span
                className={`w-1.5 h-1.5 rounded-full dot-pulsing ${connected ? "bg-emerald-500" : "bg-rose-500"}`}
              ></span>
              <span
                className={`font-mono-hud text-[10px] font-bold px-2 py-0.5 rounded border ${
                  connected
                    ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400 animate-pulse"
                    : "bg-rose-500/10 border-rose-500/30 text-rose-400"
                }`}
              >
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
        <header className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-8 pb-6 border-b border-[#9eff00]/10">
          <div>
            <div className="font-mono-hud text-xs text-[#9eff00] tracking-widest mb-1">
              {`// COMMS // CHANNEL_${activeTab.toUpperCase()}`}
            </div>
            <h2 className="text-3xl font-extrabold tracking-widest text-white uppercase font-mono-hud">
              {activeTab === "dashboard" && "OVERVIEW DASHBOARD"}
              {activeTab === "training" && "AI MODEL TRAINING LAB"}
              {activeTab === "patient" && "PATIENT GENOMIC ANALYSIS"}
              {activeTab === "offspring" && "OFFSPRING SIMULATION & SCREENING"}
            </h2>
          </div>
          <div className="flex items-center gap-4">
            <DnaSequencerSimulator speed={trainPolling ? 50 : 150} />
            <button
              onClick={() => {
                checkStatus();
                loadVcfList();
              }}
              className="flex items-center gap-2 px-4 py-2 text-xs font-mono-hud text-slate-400 hover:text-white border border-slate-800 hover:border-[#9eff00]/40 bg-[#121820]/60 transition-all hover:scale-[1.02] active:scale-[0.98]"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${trainPolling ? "animate-spin" : ""}`} />
              REFRESH
            </button>
          </div>
        </header>

        {activeTab === "dashboard" && <DashboardTab refStatus={refStatus} />}

        {activeTab === "training" && (
          <TrainingLabTab
            mounted={mounted}
            trainConfig={trainConfig}
            setTrainConfig={setTrainConfig}
            showAdvancedTrain={showAdvancedTrain}
            setShowAdvancedTrain={setShowAdvancedTrain}
            switchTrainMode={switchTrainMode}
            trainingInfo={trainingInfo}
            startingTrain={startingTrain}
            startTraining={startTraining}
            stopTraining={stopTraining}
            logsContainerRef={logsContainerRef}
            savedBenchmark={refStatus?.nt_benchmark}
          />
        )}

        {activeTab === "patient" && (
          <PatientTab
            vcfList={vcfList}
            selectedPatientVcf={selectedPatientVcf}
            setSelectedPatientVcf={setSelectedPatientVcf}
            uploadedPatientVcf={uploadedPatientVcf}
            setUploadedPatientVcf={setUploadedPatientVcf}
            pathogenicityThreshold={pathogenicityThreshold}
            setPathogenicityThreshold={setPathogenicityThreshold}
            patientLoading={patientLoading}
            handlePatientAnalysis={handlePatientAnalysis}
            patientResult={patientResult}
            selectedXaiVariant={selectedXaiVariant}
            setSelectedXaiVariant={setSelectedXaiVariant}
          />
        )}

        {activeTab === "offspring" && (
          <OffspringTab
            mounted={mounted}
            vcfList={vcfList}
            fatherVcf={fatherVcf}
            setFatherVcf={setFatherVcf}
            motherVcf={motherVcf}
            setMotherVcf={setMotherVcf}
            uploadedFatherVcf={uploadedFatherVcf}
            setUploadedFatherVcf={setUploadedFatherVcf}
            uploadedMotherVcf={uploadedMotherVcf}
            setUploadedMotherVcf={setUploadedMotherVcf}
            numSimulations={numSimulations}
            setNumSimulations={setNumSimulations}
            offspringLoading={offspringLoading}
            handleOffspringSimulation={handleOffspringSimulation}
            offspringResult={offspringResult}
          />
        )}
      </main>
    </div>
  );
}
