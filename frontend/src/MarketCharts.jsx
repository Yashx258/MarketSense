import {
  AreaChart, Area, LineChart, Line, ComposedChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, ReferenceLine, ResponsiveContainer, Cell, Pie, PieChart,
} from 'recharts';

const grid = { stroke: 'var(--border)', strokeDasharray: '3 5', vertical: false };
const axis = { tick: { fontSize: 11, fill: 'var(--muted)' }, tickLine: false, axisLine: false };
const tooltipStyle = { background: 'var(--raised)', border: '1px solid var(--line)', borderRadius: 6, color: 'var(--text)' };
const priceFields = [
  ['open', 'Open'], ['high', 'High'], ['low', 'Low'], ['close', 'Close'], ['volume', 'Volume'],
];
const formatted = (value) => value?.toLocaleString('en-PK', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) ?? 'Unavailable';
const compact = new Intl.NumberFormat('en-PK', { notation: 'compact', maximumFractionDigits: 1 });
const sessionDay = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', day: 'numeric', month: 'short' });
const dateTick = (value) => sessionDay.format(new Date(value));
const fieldValue = (row, key) => key === 'volume' ? row.volume?.toLocaleString('en-PK') ?? 'Unavailable' : formatted(row[key]);

function PriceTooltip({ active, payload }) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  return (
    <div className="price-tooltip" style={tooltipStyle}>
      <strong>{dateTick(row.date)} · Completed session</strong>
      {priceFields.map(([key, label]) => (
        <div key={key}><span>{label}</span><b>{fieldValue(row, key)}</b></div>
      ))}
    </div>
  );
}

export function PriceChart({ data }) {
  const latest = data.at(-1);
  return (
    <>
    <dl className="ohlcv" aria-label={`OHLCV on ${latest.date}`}>
      {priceFields.map(([key, label]) => <div key={key}><dt>{label}</dt><dd>{fieldValue(latest, key)}</dd></div>)}
    </dl>
    <div className="chart-caption"><span><i /> Daily close</span><span>PKR</span></div>
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart accessibilityLayer aria-label="Completed daily close in Pakistani rupees" data={data}
          syncId="stock-price" margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid {...grid} />
          <XAxis dataKey="date" {...axis} tickFormatter={dateTick} minTickGap={24} />
          <YAxis {...axis} tickFormatter={(value) => compact.format(value)} domain={['auto', 'auto']} width={48} orientation="right" />
          <Tooltip content={<PriceTooltip />} />
          <Area type="linear" dataKey="close" name="Close" stroke="var(--accent)" strokeWidth={2}
            fill="var(--accent)" fillOpacity={0.1} dot={data.length === 1} activeDot={{ r: 4 }} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
    <div className="chart-caption"><span>Volume</span><span>Shares</span></div>
    <div className="volume-chart">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart accessibilityLayer aria-label="Daily volume in shares" data={data} syncId="stock-price"
          margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid {...grid} />
          <XAxis dataKey="date" hide />
          <YAxis {...axis} tickCount={3} tickFormatter={(value) => compact.format(value)} width={48} orientation="right" />
          <Tooltip content={<PriceTooltip />} />
          <Bar dataKey="volume" fill="var(--volume)" fillOpacity={0.8} maxBarSize={15} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
    <details className="methodology-details">
      <summary>Price and volume data · {data.length} sessions</summary>
      <div className="historical-table-scroll" tabIndex={0} role="region" aria-label="Daily price and volume table">
        <table className="historical-table"><caption>Daily prices in PKR and volume in shares</caption>
          <thead><tr><th scope="col">Session</th>{priceFields.map(([key, label]) => <th key={key} scope="col">{label}</th>)}</tr></thead>
          <tbody>{[...data].reverse().map((row) => <tr key={row.date}><th scope="row">{row.date}</th>
            {priceFields.map(([key]) => <td key={key}>{fieldValue(row, key)}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </details>
    </>
  );
}

export function TechnicalCharts({ data }) {
  const { rsi, histogram } = data.at(-1);
  const rsiStatus = rsi == null ? 'Insufficient data'
    : rsi > 70 ? 'Overbought zone' : rsi < 30 ? 'Oversold zone' : 'Neutral zone';
  const histogramStatus = histogram == null ? 'Insufficient data'
    : histogram > 0 ? 'Positive momentum' : histogram < 0 ? 'Negative momentum' : 'Neutral momentum';
  const snapshot = [['RSI (14)', rsi, rsiStatus], ['MACD Histogram', histogram, histogramStatus]];

  return (
    <>
      <div className="technical-summary">
        <div className="summary-heading"><h2>Technical indicators</h2></div>
        <div className="technical-summary-grid">{snapshot.map(([label, value, status]) => (
          <div className="technical-summary-card" key={label}>
            <div className="technical-card-label">{label}</div>
            <div className="technical-card-value">{formatted(value)}</div>
            <div className="technical-card-status">{status}</div>
          </div>
        ))}</div>
      </div>
      <div className="indicators-grid">
        <section className="indicator-panel">
          <div className="indicator-header">
            <div><h3>Relative Strength Index (RSI)</h3><p>14-period momentum oscillator</p></div>
            <span className="indicator-tag">RSI (14)</span>
          </div>
          {data.some((row) => row.rsi != null) ? <div className="indicator-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart accessibilityLayer aria-label="Relative strength index by session" data={data}>
                <CartesianGrid {...grid} />
                <XAxis dataKey="date" {...axis} tickFormatter={dateTick} minTickGap={22} />
                <YAxis {...axis} domain={[0, 100]} ticks={[0, 30, 50, 70, 100]} width={48} orientation="right" />
                <Tooltip contentStyle={tooltipStyle} formatter={(value) => [formatted(value), 'RSI']} />
                <ReferenceLine y={70} stroke="var(--negative)" strokeDasharray="5 5" />
                <ReferenceLine y={30} stroke="var(--positive)" strokeDasharray="5 5" />
                <Line type="linear" dataKey="rsi" stroke="var(--blue)" strokeWidth={2} dot={data.length === 1} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div> : <p className="request-state">Insufficient price history to show RSI.</p>}
          <p className="indicator-note">Above 70: traditionally overbought · Below 30: traditionally oversold.</p>
        </section>
        <section className="indicator-panel">
          <div className="indicator-header">
            <div><h3>MACD</h3><p>Trend and momentum analysis</p></div>
            <span className="indicator-tag">12 / 26 / 9</span>
          </div>
          {data.some((row) => row.macd != null) ? <>
            <div className="indicator-chart">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart accessibilityLayer aria-label="MACD, signal and histogram by session" data={data}>
                  <CartesianGrid {...grid} />
                  <XAxis dataKey="date" {...axis} tickFormatter={dateTick} minTickGap={22} />
                  <YAxis {...axis} width={48} orientation="right" />
                  <Tooltip contentStyle={tooltipStyle} formatter={(value) => formatted(value)} />
                  <ReferenceLine y={0} stroke="var(--muted)" strokeDasharray="4 4" />
                  <Bar dataKey="histogram" name="Histogram" fillOpacity={0.55} maxBarSize={10} isAnimationActive={false}>
                    {data.map(({ date, histogram }) => <Cell key={date} fill={histogram < 0 ? 'var(--negative)' : 'var(--positive)'} />)}
                  </Bar>
                  <Line type="linear" dataKey="macd" name="MACD" stroke="var(--blue)" strokeWidth={2} dot={data.length === 1} isAnimationActive={false} />
                  <Line type="linear" dataKey="signal" name="Signal" stroke="var(--neutral)" strokeDasharray="5 3" strokeWidth={2} dot={data.length === 1} isAnimationActive={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
            <div className="indicator-legend"><span><i className="legend-macd" /> MACD</span><span><i className="legend-signal" /> Signal</span><span>Bars · Histogram</span></div>
          </> : <p className="request-state">Insufficient price history to show MACD.</p>}
        </section>
      </div>
    </>
  );
}


export function SentimentDonut({ items }) {
  return <div className="sentiment-donut" aria-hidden="true">
    <ResponsiveContainer width="100%" height="100%">
      <PieChart accessibilityLayer={false}>
        <Pie data={items} dataKey="value" nameKey="name" innerRadius="57%" outerRadius="84%"
          stroke="var(--panel)" isAnimationActive={false}>
          {items.map(({ name, color }) => <Cell key={name} fill={color} />)}
        </Pie>
      </PieChart>
    </ResponsiveContainer>
  </div>;
}