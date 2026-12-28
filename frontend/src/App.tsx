import React, { useState } from "react";

interface TaskItem {
  id: string;
  name: string;
  duration: number;
}

interface ConstraintItem {
  src: string;
  dst: string;
  rel_type: "FS" | "SS" | "FF" | "SF";
  lag: number;
  is_max: boolean;
}

interface TaskSchedule {
  task_id: string;
  duration: number;
  es: number;
  ef: number;
  ls: number;
  lf: number;
  slack: number;
  is_critical: boolean;
}

interface CPMResponse {
  feasible: boolean;
  makespan: number;
  schedules: Record<string, TaskSchedule>;
  critical_tasks: string[];
  conflict_cycle: string[] | null;
}

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

const INITIAL_TASKS: TaskItem[] = [
  { id: "A", name: "Khảo sát", duration: 3 },
  { id: "B", name: "Kiến trúc", duration: 4 },
  { id: "C", name: "UI/UX", duration: 2 },
  { id: "D", name: "Backend", duration: 6 },
  { id: "E", name: "Frontend", duration: 5 },
  { id: "F", name: "CSDL", duration: 3 },
  { id: "G", name: "Tích hợp", duration: 4 },
  { id: "H", name: "Kiểm thử", duration: 3 },
  { id: "I", name: "Tài liệu", duration: 2 },
  { id: "J", name: "Triển khai", duration: 2 },
];

const INITIAL_CONSTRAINTS: ConstraintItem[] = [
  { src: "A", dst: "B", rel_type: "FS", lag: 0, is_max: false },
  { src: "A", dst: "C", rel_type: "FS", lag: 0, is_max: false },
  { src: "B", dst: "D", rel_type: "FS", lag: 0, is_max: false },
  { src: "B", dst: "F", rel_type: "FS", lag: 0, is_max: false },
  { src: "C", dst: "E", rel_type: "FS", lag: 0, is_max: false },
  { src: "D", dst: "G", rel_type: "FS", lag: 0, is_max: false },
  { src: "F", dst: "G", rel_type: "FS", lag: 0, is_max: false },
  { src: "E", dst: "G", rel_type: "FS", lag: 0, is_max: false },
  { src: "G", dst: "H", rel_type: "FS", lag: 0, is_max: false },
  { src: "G", dst: "I", rel_type: "FS", lag: 0, is_max: false },
  { src: "H", dst: "J", rel_type: "FS", lag: 0, is_max: false },
  { src: "I", dst: "J", rel_type: "FS", lag: 0, is_max: false },
];

export default function App() {
  const [tasks, setTasks] = useState<TaskItem[]>(INITIAL_TASKS);
  const [constraints, setConstraints] = useState<ConstraintItem[]>(INITIAL_CONSTRAINTS);
  const [result, setResult] = useState<CPMResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runCPM = async () => {
    setError(null);
    try {
      const resp = await fetch(`${API_BASE}/api/cpm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tasks, constraints }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setError(data.detail || "Dữ liệu đầu vào không hợp lệ");
        return;
      }
      setResult(data);
    } catch {
      setError("Không kết nối được tới API backend.");
    }
  };

  const scale = result && result.makespan > 0 ? 520 / result.makespan : 20;

  return (
    <div style={{ fontFamily: "system-ui, sans-serif", maxWidth: 1000, margin: "24px auto", padding: 16 }}>
      <h1>ProjectCPM — Quản lý Tiến độ Đường găng</h1>
      <button onClick={runCPM} style={{ padding: "8px 16px", fontWeight: 600, cursor: "pointer" }}>
        Tính CPM & Vẽ Sơ đồ Gantt
      </button>

      {error && <div style={{ color: "#b91c1c", marginTop: 12 }}>Lỗi: {error}</div>}

      {result && !result.feasible && (
        <div style={{ background: "#fee2e2", padding: 12, marginTop: 16, borderRadius: 6 }}>
          <strong>Phát hiện hệ ràng buộc mâu thuẫn (chu trình dương): </strong>
          {result.conflict_cycle?.join(" → ")}
        </div>
      )}

      {result && result.feasible && (
        <div style={{ marginTop: 20 }}>
          <p>
            <strong>Makespan (T):</strong> {result.makespan} ngày |{" "}
            <strong>Đường găng:</strong> {result.critical_tasks.join(" → ")}
          </p>

          <h3>Sơ đồ Gantt (Đỏ = Công việc găng, Xanh = Có dự trữ)</h3>
          <svg width={660} height={tasks.length * 32 + 30} style={{ border: "1px solid #e5e7eb" }}>
            {tasks.map((t, idx) => {
              const s = result.schedules[t.id];
              if (!s) return null;
              const y = idx * 32 + 12;
              return (
                <g key={t.id}>
                  <text x={8} y={y + 15} fontSize={12}>
                    {t.id} ({t.name})
                  </text>
                  {/* Thanh dự trữ (slack) */}
                  {s.slack > 0 && (
                    <rect
                      x={120 + s.ef * scale}
                      y={y + 7}
                      width={s.slack * scale}
                      height={6}
                      fill="#cbd5e1"
                    />
                  )}
                  {/* Thanh công việc */}
                  <rect
                    x={120 + s.es * scale}
                    y={y}
                    width={Math.max(4, s.duration * scale)}
                    height={20}
                    rx={3}
                    fill={s.is_critical ? "#dc2626" : "#2563eb"}
                  />
                  <text x={124 + s.es * scale} y={y + 14} fontSize={11} fill="#fff">
                    [{s.es}–{s.ef}]
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      )}
    </div>
  );
}
