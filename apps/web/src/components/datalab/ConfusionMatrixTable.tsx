import { formatNumber } from "@/lib/api";

export default function ConfusionMatrixTable({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const max = Math.max(1, ...matrix.flat());
  return (
    <div className="overflow-x-auto">
      <table className="min-w-max border-separate border-spacing-1 text-xs">
        <thead>
          <tr className="text-slate-400">
            <th className="px-2 py-1 text-left font-medium">Aktual \ Prediksi</th>
            {labels.map((label) => (
              <th key={label} className="px-2 py-1 text-center font-medium text-slate-300">{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i] ?? i}>
              <th className="px-2 py-1 text-left font-medium text-slate-300">{labels[i]}</th>
              {row.map((value, j) => {
                const ratio = Number(value) / max;
                const alpha = value > 0 ? 0.12 + ratio * 0.5 : 0.02;
                return (
                  <td
                    key={`${i}-${j}`}
                    className="min-w-[48px] rounded-md border border-white/10 px-2 py-1.5 text-center font-mono text-slate-100"
                    style={{ backgroundColor: `rgba(34, 211, 238, ${alpha.toFixed(3)})` }}
                  >
                    {formatNumber(value)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
