import { useEffect, useMemo, useState } from 'react';
import { BarChart, Bar, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from './api/client.js';

const samplePayload = {
  transaction_amt: 429.99,
  card1: '1007',
  card4: 'visa',
  card6: 'credit',
  addr1: 410,
  addr2: 404,
  p_emaildomain: 'mailinator.com',
  product_cd: 'H',
  device_type: 'mobile',
  device_info: 'android',
  transaction_dt: Math.floor(Date.now() / 1000),
};

function KpiCard({ label, value, suffix = '' }) {
  return (
    <div className="card kpi">
      <span>{label}</span>
      <strong>{value}{suffix}</strong>
    </div>
  );
}

function ShapBars({ features = [] }) {
  if (!features.length) {
    return <p className="muted">No explanation available yet. Submit or select a flagged transaction.</p>;
  }
  const max = Math.max(...features.map((item) => Math.abs(item.shap_value)), 0.001);
  return (
    <div className="shap-list">
      {features.map((item) => (
        <div className="shap-row" key={item.name}>
          <span>{item.name}</span>
          <div className="shap-track">
            <div
              className={item.shap_value >= 0 ? 'shap-pos' : 'shap-neg'}
              style={{ width: `${Math.min(100, (Math.abs(item.shap_value) / max) * 100)}%` }}
            />
          </div>
          <code>{item.shap_value.toFixed(3)}</code>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [selected, setSelected] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState('');
  const [chartData, setChartData] = useState([]);

  async function refresh() {
    try {
      const [healthData, metricsData, alertData] = await Promise.all([api.health(), api.metrics(), api.alerts()]);
      setHealth(healthData);
      setMetrics(metricsData);
      setAlerts(alertData);
      setChartData((current) => [
        ...current.slice(-59),
        {
          time: new Date().toLocaleTimeString(),
          tps: metricsData.tps_1min,
          p99: metricsData.p99_latency_ms,
        },
      ]);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 3000);
    return () => clearInterval(id);
  }, []);

  async function runSamplePrediction() {
    try {
      const result = await api.predict({
        ...samplePayload,
        transaction_id: `ui_${Date.now()}`,
        transaction_dt: Math.floor(Date.now() / 1000),
      });
      setPrediction(result);
      setSelected(result.is_flagged ? result : null);
      await refresh();
    } catch (err) {
      setError(err.message);
    }
  }

  async function loadAlert(txnId) {
    try {
      const explanation = await api.explain(txnId);
      setSelected(explanation);
    } catch (err) {
      setError(err.message);
    }
  }

  async function reviewAlert(event, txnId) {
    event.stopPropagation();
    try {
      await api.review(txnId);
      await refresh();
    } catch (err) {
      setError(err.message);
    }
  }

  const shapFeatures = selected?.top_features || prediction?.top_features || [];

  return (
    <main>
      <header>
        <div>
          <p className="eyebrow">Real-time ML pipeline</p>
          <h1>Card Fraud Detection Engine</h1>
        </div>
        <button onClick={runSamplePrediction}>Score sample transaction</button>
      </header>

      {error && <div className="error">{error}</div>}

      <section className="grid kpis">
        <KpiCard label="TPS 1m" value={metrics?.tps_1min ?? 0} />
        <KpiCard label="P99 latency" value={metrics?.p99_latency_ms ?? 0} suffix=" ms" />
        <KpiCard label="Fraud rate 1h" value={((metrics?.fraud_rate_1h ?? 0) * 100).toFixed(2)} suffix="%" />
        <KpiCard label="Total processed" value={metrics?.total_processed ?? 0} />
      </section>

      <section className="grid two">
        <div className="card">
          <h2>Live Alerts</h2>
          <table>
            <thead>
              <tr>
                <th>Txn</th>
                <th>Score</th>
                <th>Threshold</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {alerts.map((alert) => (
                <tr key={alert.txn_id} onClick={() => loadAlert(alert.txn_id)}>
                  <td>{alert.txn_id}</td>
                  <td>{Number(alert.fraud_score).toFixed(3)}</td>
                  <td>{Number(alert.threshold_at_time).toFixed(3)}</td>
                  <td>
                    {alert.reviewed ? (
                      <span className="badge ok">reviewed</span>
                    ) : (
                      <button className="link" onClick={(e) => reviewAlert(e, alert.txn_id)}>
                        Acknowledge
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {!alerts.length && <p className="muted">No alerts yet. Score the sample transaction to generate data.</p>}
        </div>

        <div className="card">
          <h2>SHAP-style Explanation</h2>
          {selected && (
            <p className="muted">
              Transaction <strong>{selected.txn_id}</strong> scored <strong>{Number(selected.fraud_score).toFixed(3)}</strong>
            </p>
          )}
          <ShapBars features={shapFeatures} />
        </div>
      </section>

      <section className="grid two">
        <div className="card">
          <h2>TPS</h2>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="time" hide />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="tps" stroke="#2563eb" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="card">
          <h2>P99 Latency</h2>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={chartData.slice(-20)}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="time" hide />
              <YAxis />
              <Tooltip />
              <Bar dataKey="p99" fill="#dc2626" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <footer>
        Backend status: <strong>{health?.status || 'unknown'}</strong>
      </footer>
    </main>
  );
}
