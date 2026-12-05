import { lazy, Suspense, useEffect, useState } from 'react';
import { endpoint, useApi } from './api';
import './App.css';

const loadCharts = () => import('./MarketCharts');
const SentimentDonut = lazy(() => loadCharts().then(({ SentimentDonut: Donut }) => ({ default: Donut })));
const PriceChart = lazy(() => loadCharts().then(({ PriceChart: Chart }) => ({ default: Chart })));
const TechnicalCharts = lazy(() => loadCharts().then(({ TechnicalCharts: Charts }) => ({ default: Charts })));

const menuItems = [
  { icon: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z', name: 'Market Overview', href: '/market' },
  { icon: 'M3 3v18h18M6 15l5-5 4 3 6-7', name: 'Stock Analysis', href: '/stocks' },
  { icon: 'M4 4h16v16H4zM8 8h8M8 12h8M8 16h5', name: 'News & Sentiment', href: '/news' },
  { icon: 'M7 3h10M9 3v7l-5 9a1 1 0 0 0 1 2h14a1 1 0 0 0 1-2l-5-9V3M7 16h10', name: 'Methodology', href: '/methodology' },
];
const stockHref = (symbol) => '/stocks?' + new URLSearchParams({ symbol });
const variant = 'headline_lead';
const pageDate = new Intl.DateTimeFormat('en-GB', { timeZone: 'Asia/Karachi', dateStyle: 'medium' });
const sentimentLabels = [
  { key: 'positive', name: 'Positive', color: 'var(--positive)' },
  { key: 'negative', name: 'Negative', color: 'var(--negative)' },
  { key: 'neutral', name: 'Neutral', color: 'var(--neutral)' },
  { key: 'unscored', name: 'Unscored', color: 'var(--muted)' },
];
const models = { E0: 'Technical Model', B2: 'Experimental Hybrid Model' };
const timeframes = ['1M', '3M', '6M', '1Y'];
const pkDate = new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Karachi', dateStyle: 'short' });
const pkTime = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'Asia/Karachi', dateStyle: 'medium', timeStyle: 'short',
});
const number = (value) => value == null ? 'Unavailable' : value.toLocaleString('en-PK');
const fixed = (value, places = 2) => value == null ? 'Unavailable' : value.toFixed(places);
const signed = (value, places = 2) => `${value > 0 ? '+' : ''}${value.toFixed(places)}`;
const date = (value) => value ? pageDate.format(new Date(value)) : 'Unavailable';
const sourceNames = { dawn_business: 'Dawn Business', business_recorder: 'Business Recorder', profit_pakistan_today: 'Profit · Pakistan Today' };
const sourceName = (source) => sourceNames[source] ?? source.replaceAll('_', ' ');

function Icon({ path }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={path} /></svg>;
}

function Distribution({ items }) {
  const total = items.reduce((sum, item) => sum + item.value, 0);
  return <>
    <div className="distribution-track" aria-hidden="true">
      {items.filter(({ value }) => value > 0).map(({ name, value, color }) => (
        <span key={name} style={{ flexGrow: value, background: color }} />
      ))}
    </div>
    <dl className="distribution-legend">{items.map(({ name, value, color }) => <div key={name}>
      <dt><i style={{ background: color }} />{name}</dt>
      <dd>{number(value)} <span>{total ? (value / total * 100).toFixed(1) : '0.0'}%</span></dd>
    </div>)}</dl>
  </>;
}

function RequestState({ request, label, empty }) {
  if (request.loading) return <div className="request-state loading-state" role="status">
    <span>Loading {label}…</span><span className="skeleton" aria-hidden="true" />
  </div>;
  if (request.error?.status === 404 && empty) {
    return <p className="request-state" role="status">{empty} {request.error.message}</p>;
  }
  if (request.error) return (
    <div className="request-state" role="alert">
      <p>{label} unavailable. {request.error.message}</p>
      <button className="secondary-btn" onClick={request.retry}>Retry</button>
    </div>
  );
  if (empty) return <p className="request-state" role="status">{empty}</p>;
  return null;
}

function StockOptions({ stocks }) {
  return stocks.map(({ symbol, company_name }) => (
    <option key={symbol} value={symbol}>{company_name ? `${symbol} — ${company_name}` : symbol}</option>
  ));
}

function breadthItems(breadth) {
  return [
    { name: 'Advancing', value: breadth.advancing, color: 'var(--positive)' },
    { name: 'Declining', value: breadth.declining, color: 'var(--negative)' },
    { name: 'Unchanged', value: breadth.unchanged, color: 'var(--muted)' },
  ];
}

const pipeline = [
  ['Collect', 'Completed PSX sessions and financial news'],
  ['Prepare', 'Technical indicators and FinBERT sentiment'],
  ['Analyze', 'Estimate five-session price direction'],
  ['Explain', 'Show how inputs move the model score'],
];

function Pipeline() {
  return <ol className="research-pipeline" aria-label="Research pipeline">
    {pipeline.map(([title, detail]) => <li key={title}><strong>{title}</strong><span>{detail}</span></li>)}
  </ol>;
}

const features = [
  ['Market Overview', 'Read session breadth and browse tracked PSX companies.'],
  ['Technical Analysis', 'Explore price, volume, RSI and MACD for individual stocks.'],
  ['News & Sentiment', 'Read publisher headlines and filter stored sentiment scores.'],
  ['Explainable AI', 'See model inputs, test results and the limits of each prediction.'],
];

function Landing({ universe, navigate }) {
  const overview = useApi('/overview');
  const data = overview.data;
  const [query, setQuery] = useState('');
  const term = query.trim().toLowerCase();
  const matches = (universe.data ?? []).filter(({ symbol, company_name }) =>
    symbol.toLowerCase().includes(term) || company_name?.toLowerCase().includes(term));
  const [selection, setSelection] = useState('');
  return <div className="landing">
    <section className="landing-hero">
      <div className="landing-intro">
        <span className="eyebrow hero-kicker">Pakistan Stock Exchange research</span>
        <h1>Understand the market beyond the numbers.</h1>
        <p>Explore Pakistan Stock Exchange data, financial-news sentiment and explainable AI-powered market insights in one place.</p>
        <div className="hero-actions">
          <a className="primary-btn" href="/market">Explore Market <span aria-hidden="true">→</span></a>
          <a className="secondary-btn" href="#how-it-works">How It Works</a>
        </div>
        <form className="landing-search" onSubmit={(event) => { event.preventDefault(); if (selection) navigate(stockHref(selection)); }}>
          <label htmlFor="landing-search">Find a PSX company</label>
          <input id="landing-search" type="search" placeholder="Search by company or symbol" value={query}
            onChange={(event) => { setQuery(event.target.value); setSelection(''); }} />
          <div className="landing-search-row">
            <select id="landing-stock" aria-label="Matching PSX companies" value={selection} disabled={!matches.length} onChange={(event) => setSelection(event.target.value)}>
              <option value="">{matches.length ? 'Choose a matching company' : 'No matching companies'}</option>
              <StockOptions stocks={matches} />
            </select>
            <button className="secondary-btn" disabled={!selection}>Analyze stock</button>
          </div>
          <RequestState request={universe} label="stock list" empty={universe.data?.length === 0 ? 'No tracked companies are available.' : null} />
        </form>
      </div>
      <section className="market-snapshot" aria-labelledby="snapshot-title">
        <div className="snapshot-head">
          <span className="snapshot-icon"><Icon path="M3 17l5-5 4 3 8-9M15 6h5v5" /></span>
          <div><h2 id="snapshot-title">Market snapshot</h2><p>Tracked PSX stocks</p></div>
        </div>
        <RequestState request={overview} label="market snapshot" />
        {data && <>
          <dl className="snapshot-metrics">
            <div><dt>Tracked stocks</dt><dd>{number(data.stocks_tracked)}</dd></div>
            <div><dt>Latest completed session</dt><dd>{date(data.latest_market_session)}</dd></div>
          </dl>
          <div className="snapshot-breadth"><h3>Session breadth</h3>
            {data.market_breadth.comparison_session ? <Distribution items={breadthItems(data.market_breadth)} />
              : <p>A comparable session is unavailable.</p>}
          </div>
          <div className="snapshot-foot"><span>Scored financial news</span><strong>{number(data.news_sentiment.positive + data.news_sentiment.negative + data.news_sentiment.neutral)}</strong></div>
        </>}
      </section>
    </section>
    <section className="landing-section">
      <h2>Explore MarketSense</h2>
      <div className="feature-grid">{features.map(([title, detail], index) =>
        <a className="feature-link" href={menuItems[index].href} key={title}>
          <span className="feature-icon"><Icon path={menuItems[index].icon} /></span>
          <h3>{title}</h3><p>{detail}</p><span className="feature-arrow" aria-hidden="true">↗</span>
        </a>
      )}</div>
    </section>
    <section className="landing-section workflow-section" id="how-it-works">
      <div className="section-heading"><h2>How it works</h2><a href="/methodology">Read the methodology →</a></div>
      <Pipeline />
    </section>
  </div>;
}

const stockColumns = [['symbol', 'Symbol'], ['company_name', 'Company'], ['sector', 'Sector'], ['status', 'Status']];
const directoryPageSize = 10;

function StockDirectory({ universe }) {
  const [query, setQuery] = useState('');
  const [sector, setSector] = useState('');
  const [sort, setSort] = useState({ key: 'symbol', direction: 1 });
  const [page, setPage] = useState(1);
  const stocks = universe.data ?? [];
  const sectors = [...new Set(stocks.map((stock) => stock.sector).filter(Boolean))].sort();
  const term = query.trim().toLowerCase();
  const matching = stocks.filter((stock) =>
    (!sector || stock.sector === sector) &&
    [stock.symbol, stock.company_name].some((value) => value?.toLowerCase().includes(term))
  ).sort((a, b) => sort.direction * (a[sort.key] ?? '').localeCompare(b[sort.key] ?? ''));
  const pages = Math.ceil(matching.length / directoryPageSize);
  function changeSort(key) {
    setSort({ key, direction: sort.key === key ? -sort.direction : 1 });
    setPage(1);
  }

  return <section className="surface directory">
    <h2>Tracked stocks</h2>
    <div className="directory-filters">
      <div><label htmlFor="directory-search">Symbol or company</label>
        <input id="directory-search" type="search" placeholder="Search stocks" value={query} onChange={(event) => { setQuery(event.target.value); setPage(1); }} /></div>
      <div><label htmlFor="directory-sector">Sector</label>
        <select id="directory-sector" value={sector} onChange={(event) => { setSector(event.target.value); setPage(1); }}>
          <option value="">All sectors</option>{sectors.map((value) => <option key={value}>{value}</option>)}
        </select></div>
    </div>
    <RequestState request={universe} label="tracked stocks" empty={universe.data && !matching.length ? 'No stocks match these filters.' : null} />
    {matching.length > 0 && <>
      <div className="historical-table-scroll" tabIndex={0} role="region" aria-label="Tracked stocks table">
        <table className="historical-table directory-table" aria-label="Tracked stocks">
          <thead><tr>{stockColumns.map(([key, label]) => <th key={key} scope="col"
            aria-sort={sort.key === key ? (sort.direction === 1 ? 'ascending' : 'descending') : undefined}>
            <button type="button" onClick={() => changeSort(key)}>{label}{sort.key === key && <span aria-hidden="true">{sort.direction === 1 ? ' ↑' : ' ↓'}</span>}</button>
          </th>)}</tr></thead>
          <tbody>{matching.slice((page - 1) * directoryPageSize, page * directoryPageSize).map((stock) => <tr key={stock.symbol}>
            <th scope="row"><a href={stockHref(stock.symbol)}>{stock.symbol}</a></th>
            <td>{stock.company_name || 'Unavailable'}</td><td>{stock.sector || 'Unavailable'}</td><td>{stock.status}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <div className="directory-pagination">
        <span role="status">{number(matching.length)} matching stocks</span>
        {pages > 1 && <div className="pagination" aria-label="Stock directory pagination">
          <button className="secondary-btn" disabled={page === 1} onClick={() => setPage(page - 1)}>Previous</button>
          <span>Page {page} of {pages}</span>
          <button className="secondary-btn" disabled={page === pages} onClick={() => setPage(page + 1)}>Next</button>
        </div>}
      </div>
    </>}
  </section>;
}

function Overview({ health, universe }) {
  const overview = useApi('/overview');
  const news = useApi(endpoint('/news', { variant, page_size: 4 }));
  const data = overview.data;
  const fresh = health.data?.freshness;
  const breadth = data?.market_breadth;
  const sentiment = data?.news_sentiment;
  return <div className="dashboard-content market-dashboard">
    <header className="page-heading">
      <div><span className="eyebrow">Pakistan Stock Exchange</span><h1>Market Overview</h1>
        <p>Completed-session activity across tracked stocks and recent financial news.</p></div>
    </header>
    <RequestState request={overview} label="market overview" />
    {data && <section className="session-band" aria-label="Latest market session">
      <div className="session-date"><span className="stat-label">Completed session · PKT</span>
        <strong>{date(data.latest_market_session)}</strong><span>{number(data.stocks_tracked)} stocks tracked</span>
      {fresh && <span className={'market-tag ' + (fresh.price_status === 'current' ? '' : 'unavailable')}>
        {fresh.price_status === 'current' ? 'Price data current' : 'Price data ' + fresh.price_status}
      </span>}
      </div>
      <div className="session-breadth"><h2>Market breadth</h2>
        <p className="muted-text">Tracked stocks vs. {date(breadth.comparison_session)} · {breadth.without_comparison} without a comparable close</p>
        {breadth.comparison_session ? <Distribution items={breadthItems(breadth)} /> : <p>A comparable session is unavailable.</p>}
      </div>
    </section>}
    <div className="market-content-grid">
      <StockDirectory universe={universe} />
      <section className="surface recent-news">
        <div className="section-heading"><h2>Recent news</h2><a href="/news">View all →</a></div>
        <RequestState request={news} label="recent news" empty={news.data?.items.length === 0 ? 'No articles are available.' : null} />
        {news.data?.items.map((article) => <article key={article.article_id}>
          <p className="muted-text">{sourceName(article.source)} · {date(article.published_date ?? article.published_at)}</p>
          <h3><ArticleTitle article={article} /></h3><SentimentBadge sentiment={article.sentiment} />
        </article>)}
      </section>
    </div>
    {sentiment && <details className="market-archive">
      <summary>Archived news sentiment</summary>
      <p className="muted-text">Stored FinBERT headline + lead scores</p>
      <Distribution items={sentimentLabels.map((item) => ({ ...item, value: sentiment[item.key] }))} />
    </details>}
    <section className="info-panel">
      <h2>Data freshness</h2>
      <RequestState request={health} label="data freshness" />
      {health.data && !health.data.database_available && <p role="alert">The database is unavailable.</p>}
      {fresh && <>
        <p>Latest published news {date(fresh.latest_news_date)} · Latest scored publication {date(fresh.latest_scored_news_date)}</p>
        <p>Last sentiment processing {date(fresh.latest_sentiment_processed_at)} · Verified sentiment coverage {fresh.sentiment_coverage_status}</p>
      </>}
      <p>Market breadth describes tracked stocks. Official PSX index data is unavailable.</p>
    </section>
  </div>;
}


function StockAnalysis({ universe, health, selection, navigate }) {
  const [timeframe, setTimeframe] = useState('1M');
  const stocks = universe.data ?? [];
  const stock = selection ? stocks.find((item) => item.symbol === selection) : stocks[0];
  const symbol = stock?.symbol;
  const path = symbol && `/stocks/${encodeURIComponent(symbol)}`;
  const detail = useApi(path);
  const history = useApi(path && endpoint(`${path}/history`, { timeframe }));
  const observations = history.data?.observations ?? [];
  const change = detail.data?.change;
  const changePercent = detail.data?.change_percent;
  const detailDate = detail.data?.trading_date;
  const stale = health.data?.freshness?.price_status === 'stale'
    || (detailDate && health.data?.freshness?.latest_price_date > detailDate);

  return (
    <div className="stock-analysis">
      <header className="terminal-header">
        <div className="terminal-identity">
          <span className="eyebrow">Stock Analysis</span>
          <h1>{stock?.company_name || symbol || 'Choose a company'}</h1>
          {stock?.company_name && <span className="symbol-badge">{symbol}</span>}
          <RequestState request={detail} label="latest close" />
          {detail.data && <div className="terminal-quote">
            <div className="current-price">{detail.data.latest_close == null ? 'Unavailable' : 'PKR ' + fixed(detail.data.latest_close)}</div>
            {change != null && changePercent != null && <div className={`price-change ${change < 0 ? 'negative' : change > 0 ? 'positive' : 'neutral'}`}>
              {signed(change)} PKR ({signed(changePercent)}%) <span>vs. previous close</span>
            </div>}
            <p className={stale ? 'freshness-warning' : 'muted-text'}>Latest price session {date(detailDate)} · PKT{stale ? ' · No up-to-date stock price' : ''}</p>
          </div>}
        </div>
        <div className="terminal-selection">
          <label htmlFor="stock-select">Company</label>
          <select id="stock-select" value={symbol ?? ''} disabled={!stocks.length} onChange={(event) => navigate(stockHref(event.target.value), false)}>
            {!symbol && <option value="">Select a company</option>}
            <StockOptions stocks={stocks} />
          </select>
          {symbol && <a className="jump-link" href="#prediction-panel">Go to predictions ↓</a>}
        </div>
      </header>
      <RequestState request={universe} label="stock universe" empty={universe.data && !symbol ? selection && stocks.length ? 'This symbol is outside the tracked universe. Choose another company.' : 'No tracked companies are available.' : null} />
      {stock && <div className="terminal-grid">
        <div className="price-chart-panel terminal-chart">
          <div className="chart-top">
            <h2>Price history</h2>
            <div className="timeframe-buttons" aria-label="Price timeframe">
              {timeframes.map((period) => <button key={period} className={period === timeframe ? 'selected' : ''}
                aria-pressed={period === timeframe} onClick={() => setTimeframe(period)}>{period}</button>)}
            </div>
          </div>
          <RequestState request={history} label="price history" empty={history.data && !observations.length ? 'No completed price observations are available.' : null} />
          {observations.length > 0 && <><Suspense fallback={<RequestState request={{ loading: true }} label="price chart" />}>
            <PriceChart data={observations} />
          </Suspense>
            <div className="chart-footer"><span>{observations.length} observed sessions · {observations[0].date} to {observations.at(-1).date}</span><span>{history.data.change_percent == null ? 'PSX daily close' : timeframe + ' change ' + signed(history.data.change_percent) + '%'}</span></div>
          </>}
        </div>
        <div className="terminal-analysis"><AISignalPanel key={symbol} symbol={symbol} health={health} /></div>
        <div className="terminal-details">
          {observations.length > 0 && <Suspense fallback={<RequestState request={{ loading: true }} label="indicator charts" />}>
            <TechnicalCharts data={observations} />
          </Suspense>}
          <StockNews symbol={symbol} />
        </div>
      </div>}
    </div>
  );
}

function articleLink(url) {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    return ['http:', 'https:'].includes(parsed.protocol) ? parsed.href : null;
  } catch {
    return null;
  }
}

function ArticleTitle({ article }) {
  const url = articleLink(article.url);
  return url ? <a href={url} target="_blank" rel="noopener noreferrer">{article.headline}</a> : article.headline;
}

function SentimentBadge({ sentiment }) {
  const key = sentiment?.sentiment_label ?? 'unscored';
  return <span className={`sentiment-badge ${key}`}>{sentimentLabels.find((item) => item.key === key)?.name ?? key}</span>;
}

function StockNews({ symbol }) {
  const params = { symbol, variant };
  const summary = useApi(endpoint('/sentiment/summary', params));
  const news = useApi(endpoint('/news', { ...params, page_size: 3 }));
  return (
    <section className="stock-news-panel">
      <div className="stock-news-header"><div><h2>Company news</h2><p>Archived financial news for {symbol} · FinBERT headline + lead</p></div></div>
      <RequestState request={summary} label="stock sentiment" />
      {summary.data && <div className="stock-news-stats">{sentimentLabels.map(({ key, name, color }) => (
        <div className="stock-news-stat" key={key}><span>{name}</span><strong style={{ color }}>{number(summary.data[key])}</strong></div>
      ))}</div>}
      <div className="stock-news-list">
        <RequestState request={news} label="stock news" empty={news.data && !news.data.items.length ? 'No stored articles for this company.' : null} />
        {news.data?.items.map((article) => <article className="stock-news-article" key={article.article_id}>
          <div><h4><ArticleTitle article={article} /></h4><p>{sourceName(article.source)} · {date(article.published_date ?? article.published_at)}</p></div>
          <SentimentBadge sentiment={article.sentiment} />
        </article>)}
      </div>
    </section>
  );
}

function NewsSentiment({ universe }) {
  const [filters, setFilters] = useState({ symbol: '', start_date: '', end_date: '', sentiment: '', page: 1 });
  const { symbol, start_date, end_date, sentiment, page } = filters;
  const invalid = Boolean(start_date && end_date && start_date > end_date);
  const scope = { symbol, start_date, end_date, variant };
  const summary = useApi(!invalid && endpoint('/sentiment/summary', scope));
  const news = useApi(!invalid && endpoint('/news', { ...scope, sentiment, page, page_size: 10 }));
  const update = (key, value) => setFilters((previous) => ({ ...previous, [key]: value, page: 1 }));
  const distribution = summary.data && sentimentLabels.map((item) => ({ ...item, value: summary.data[item.key] }));
  const total = distribution?.reduce((sum, item) => sum + item.value, 0) ?? 0;
  const pageCount = news.data ? Math.ceil(news.data.total / news.data.page_size) : 0;

  return (
    <div className="news-page">
      <div className="news-heading"><div>
        <h1>News &amp; Sentiment</h1>
        <p>PSX financial news with stored FinBERT headline + lead scores.</p>
      </div></div>
      <div className="news-toolbar">
        <div className="news-filters" aria-label="Article sentiment">
          {[{ key: '', name: 'All' }, ...sentimentLabels].map(({ key, name }) => (
            <button key={key} className={key === sentiment ? 'selected' : ''} aria-pressed={key === sentiment}
              onClick={() => update('sentiment', key)}>{name}</button>
          ))}
        </div>
        <details className="news-advanced">
          <summary>Company and dates</summary>
      <div className="company-filter-panel filter-controls">
        <div>
          <label htmlFor="news-company">SELECT COMPANY</label>
          <select id="news-company" value={symbol} onChange={(event) => update('symbol', event.target.value)}>
            <option value="">All Companies</option><StockOptions stocks={universe.data ?? []} />
          </select>
        </div>
        <div><label htmlFor="news-from">FROM DATE (PKT)</label>
          <input id="news-from" type="date" value={start_date} aria-invalid={invalid} aria-describedby={invalid ? 'news-date-error' : undefined}
            onChange={(event) => update('start_date', event.target.value)} /></div>
        <div><label htmlFor="news-through">THROUGH DATE (PKT)</label>
          <input id="news-through" type="date" value={end_date} aria-invalid={invalid} aria-describedby={invalid ? 'news-date-error' : undefined}
            onChange={(event) => update('end_date', event.target.value)} /></div>
      </div>
        </details>
      </div>
      <RequestState request={universe} label="company filter" />
      {invalid && <p className="request-state" id="news-date-error" role="alert">The start date must be on or before the end date.</p>}
      <div className="news-portal">
        <section className="news-feed" aria-labelledby="feed-title">
          <div className="section-heading"><h2 id="feed-title">Financial news</h2>
            {news.data && <p role="status">{number(news.data.total)} matching articles</p>}
          </div>
      <RequestState request={news} label="articles" empty={news.data && !news.data.items.length ? 'No articles match these filters.' : null} />
      <div className="news-list">{news.data?.items.map((article) => (
        <article className="news-card" key={article.article_id}>
          <div className="news-card-top">
            <span className="news-source">{sourceName(article.source)}</span>
            {article.symbols.length > 0 && <span className="news-stock">{article.symbols.join(', ')}</span>}
            <span className="news-date">{article.published_at ? `${pkTime.format(new Date(article.published_at))} PKT`
              : article.published_date ? article.published_date : 'Publication date unavailable'}</span>
          </div>
          <h3><ArticleTitle article={article} /></h3>
                    {article.lead_text && <details className="article-lead"><summary>Article lead</summary><p>{article.lead_text}</p></details>}
          <div className="news-card-footer">
            <div className="news-sentiment-details">
              <SentimentBadge sentiment={article.sentiment} />
              {articleLink(article.url) && <a className="publisher-link" href={articleLink(article.url)} target="_blank" rel="noopener noreferrer">Original publisher ↗</a>}
              {article.sentiment && <span className="muted-text">
                Positive {fixed(article.sentiment.positive_score, 3)} · Negative {fixed(article.sentiment.negative_score, 3)} · Neutral {fixed(article.sentiment.neutral_score, 3)}
              </span>}
            </div>
          </div>
        </article>
      ))}</div>
      {pageCount > 1 && <div className="pagination" aria-label="News pagination">
        <button className="secondary-btn" disabled={page <= 1} onClick={() => setFilters((previous) => ({ ...previous, page: previous.page - 1 }))}>Previous</button>
        <span>Page {news.data.page} of {number(pageCount)}</span>
        <button className="secondary-btn" disabled={page >= pageCount} onClick={() => setFilters((previous) => ({ ...previous, page: previous.page + 1 }))}>Next</button>
      </div>}
        </section>
        <aside className="sentiment-rail" aria-labelledby="sentiment-title">
          <h2 id="sentiment-title">Sentiment distribution</h2>
          <RequestState request={summary} label="sentiment summary" />
          {distribution && <>
            {total > 0 ? <>
              <Suspense fallback={<RequestState request={{ loading: true }} label="sentiment chart" />}>
                <SentimentDonut items={distribution} />
              </Suspense>
              <dl className="donut-legend">{distribution.map(({ name, value, color }) => <div key={name}>
                <dt><i style={{ background: color }} />{name}</dt><dd>{number(value)} <span>{(100 * value / total).toFixed(1)}%</span></dd>
              </div>)}</dl>
              <p className="muted-text">Percentages are of all {number(total)} articles matching the company and date filters, including unscored articles. Sentiment tabs filter the feed only.</p>
            </> : <p className="request-state">No articles for this company and date range.</p>}
            <p className="muted-text">Latest scored publication in this selection {date(summary.data.latest_scored_publication_at)}</p>
          </>}
        </aside>
      </div>
    </div>
  );
}

const technicalLabels = {
  oc_ret: 'Open-to-close return', hl_range: 'High–low range', gap_open: 'Opening price gap',
  vol_20d: '20-session return volatility', log_volume: 'Log trading volume',
  vol_ratio_5_20: '5-to-20-session volume ratio', rsi: 'Relative Strength Index (14)',
  macd_pct: 'MACD as a share of close', macd_signal_pct: 'MACD signal as a share of close',
  macd_hist_pct: 'MACD histogram as a share of close',
};
const sentimentFeatures = {
  pos: 'positive score', neg: 'negative score', neu: 'neutral score',
  net_sentiment: 'net sentiment', news_count: 'article count',
};
const sentimentStatus = {
  ready: 'Verified sentiment inputs', no_news: 'Verified window with no articles',
  unscored: 'Qualifying articles lack stored scores', stale: 'Verified coverage ends before the prediction cutoff',
  unverified: 'Full sentiment coverage could not be verified',
};

function featureLabel(feature) {
  if (technicalLabels[feature]) return technicalLabels[feature];
  const returns = /^ret_(\d+)d$/.exec(feature);
  if (returns) return `${returns[1]}-session return`;
  const average = /^close_sma(\d+)_ratio$/.exec(feature);
  if (average) return `Close vs. ${average[1]}-session moving average`;
  const sentiment = /^hl_lead_(market|company)_(.+)_(\d+)d$/.exec(feature);
  if (sentiment) {
    const [, scope, key, sessions] = sentiment;
    return `${scope === 'market' ? 'Market' : 'Company'} ${sentimentFeatures[key] ?? key} · ${sessions} sessions`;
  }
  const flag = /^hl_lead_has_(company_)?news_(\d+)d$/.exec(feature);
  if (flag) return `${flag[1] ? 'Company' : 'Market'} news present · ${flag[2]} sessions`;
  return feature.replaceAll('_', ' ');
}

function AISignalPanel({ symbol, health }) {
  const [model, setModel] = useState('E0');
  const [asOf, setAsOf] = useState('');
  const prediction = useApi(endpoint(`/predictions/${encodeURIComponent(symbol)}`, { model, as_of: asOf }));
  const data = prediction.data;
  const fresh = health.data?.freshness;
  const scale = data?.shap_output_space === 'raw_log_odds' ? 'raw log-odds' : data?.shap_output_space;
  const maxContribution = Math.max(...(data?.top_shap_features ?? []).map((item) => Math.abs(item.contribution)), 0);

  return (
    <section className="ai-signal-panel" id="prediction-panel">
      <div className="ai-signal-header"><div>
        <h2>Predictions · {symbol}</h2>
        <p>Direction of the raw close over five observed trading sessions.</p>
      </div></div>
      <div className="filter-controls prediction-controls">
        <div><label htmlFor="prediction-model">Prediction model</label>
          <select id="prediction-model" value={model} onChange={(event) => setModel(event.target.value)}>
            {Object.entries(models).map(([key, name]) => <option key={key} value={key}>{key} — {name}</option>)}
          </select></div>
        <div><label htmlFor="prediction-date">Historical as-of date (PKT)</label>
          <input id="prediction-date" type="date" value={asOf} max={pkDate.format(new Date())}
            onChange={(event) => setAsOf(event.target.value)} /></div>
        {asOf && <button className="secondary-btn" onClick={() => setAsOf('')}>Use latest session</button>}
      </div>
      <p className="muted-text">Latest market price session {date(fresh?.latest_price_date)} · Latest scored news publication {date(fresh?.latest_scored_news_date)}</p>
      <RequestState request={prediction} label="prediction" empty={prediction.error?.status === 404
        ? 'Prediction unavailable for this session. Choose another historical as-of date.' : null} />
      {data && <>
        {data.price_status === 'stale' && <p className="freshness-warning" role="status">Stale price inputs. This result uses the last available completed session.</p>}
        {asOf && <p className="muted-text">Historical analysis · Requested {asOf} · Resolved to the completed session below.</p>}
        {data.fallback_reason && <p className="freshness-warning" role="status">Requested {data.requested_model}; served {data.model} ({models[data.model]}). {data.fallback_reason}</p>}
        <div className="ai-signal-result">
          <span>{data.model} — {models[data.model]} · {data.model_version}</span>
          <div className="prediction-metrics">
            <div><span>Predicted direction</span><strong className={data.predicted_direction === 'up' ? 'positive-text' : 'neutral-text'}>{data.predicted_direction === 'up' ? 'Up' : 'Down or flat'}</strong></div>
            <div><span>Upward model score · uncalibrated</span><strong>{fixed(data.probability_up, 4)}</strong></div>
            <div><span>Frozen decision threshold</span><strong>{fixed(data.classification_threshold, 4)}</strong></div>
          </div>
          <p>Prediction cutoff {pkTime.format(new Date(data.prediction_timestamp))} PKT · Horizon {data.horizon_sessions} trading sessions</p>
          <p>Latest price input session {date(data.latest_available_data_timestamp)}
            {data.sentiment.latest_scored_publication_at && ` · Latest scored publication in window ${date(data.sentiment.latest_scored_publication_at)}`}</p>
          {data.requested_model === 'B2' && <p>Sentiment input status: {sentimentStatus[data.sentiment.status] ?? data.sentiment.status}</p>}
        </div>
        <div className="ai-factor-section">
          <h3>SHAP Contributions</h3>
          {data.top_shap_features.length ? <>
            <p className="muted-text">Output scale {scale} · Baseline {fixed(data.shap_baseline, 4)}. Positive values raise the upward model score and negative values lower it.</p>
            <div className="shap-axis" aria-hidden="true"><span>Lowers score</span><span>0</span><span>Raises score</span></div>
            <div className="ai-factor-list">{data.top_shap_features.map(({ feature, contribution }) => (
              <div className="ai-factor" key={feature}>
                <div className="ai-factor-top"><span>{featureLabel(feature)}</span>
                  <strong className={contribution < 0 ? 'negative-text' : 'positive-text'}>{signed(contribution, 4)}</strong></div>
                <div className="shap-track" aria-hidden="true"><div className={contribution < 0 ? 'shap-negative' : 'shap-positive'}
                  style={{ width: `${maxContribution ? Math.abs(contribution) / maxContribution * 50 : 0}%` }} /></div>
              </div>
            ))}</div>
          </> : <p className="request-state">Individual SHAP explanations are unavailable for this prediction.</p>}
          <p className="muted-text">SHAP attributes the model’s score to its inputs. It cannot establish causal relationships.</p>
        </div>
      </>}
      <div className="ai-explanation">
        <p>The models showed limited predictive reliability in historical testing and are intended for academic decision support.</p>
      </div>
    </section>
  );
}

const metricColumns = [
  ['roc_auc', 'ROC-AUC'], ['accuracy', 'Accuracy'], ['balanced_accuracy', 'Balanced accuracy'],
  ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1'], ['threshold', 'Threshold'],
];
const comparisonModels = [
  ['E0', 'Technical indicators'], ['B1', 'Technical indicators + headline sentiment'], ['B2', 'Technical indicators + headline and lead sentiment'],
];

function EvaluationPlot({ rows, reference, referenceLabel }) {
  const bound = Math.max(0.01, ...rows.flatMap(({ interval }) => interval.map(Math.abs)));
  const radius = Math.ceil(bound * 100) / 100;
  const [left, right] = reference === 0.5 ? [0, 1] : [-radius, radius];
  const position = (value) => (value - left) / (right - left) * 100;
  return <div className="evaluation-plot">
    {rows.map(({ label, estimate, interval }) => <div className="evaluation-row" key={label}>
      <strong>{label}</strong>
      <div className="interval-track" aria-hidden="true" style={{ '--reference': `${position(reference)}%` }}>
        <span className="interval-line" style={{ left: `${position(interval[0])}%`, width: `${position(interval[1]) - position(interval[0])}%` }} />
        <span className="interval-point" style={{ left: `${position(estimate)}%` }} />
      </div>
      <span className="interval-value">{fixed(estimate, 4)} <span>[{interval.map((value) => fixed(value, 4)).join(', ')}]</span></span>
    </div>)}
    <p className="muted-text">Point estimate and 95% interval · Scale {fixed(left)} to {fixed(right)} · Dotted reference {referenceLabel}</p>
  </div>;
}

function Methodology() {
  const evaluation = useApi('/models/evaluation');
  const report = evaluation.data?.frozen_evaluation;
  return (
    <div className="dashboard-content methodology-page">
      <div className="stock-heading"><div><h1>Methodology</h1><p>Data, prediction target, and frozen historical evaluation.</p></div></div>
      <section className="methodology-panel">
        <h2>From market data to an explanation</h2>
        <Pipeline />
        <div className="model-grid">{comparisonModels.map(([code, description]) => <div key={code}>
          <strong>{code}</strong><span>{description}</span>
          <small>{code === 'E0' ? 'Default operational model' : code === 'B1' ? 'Historical comparison only' : 'Experimental model with availability checks'}</small>
        </div>)}</div>
        <details className="methodology-details">
          <summary>Data, prediction target and evaluation split</summary>
        <p>MarketSense uses historical Pakistan Stock Exchange daily open, high, low, close and volume data from completed sessions. The technical inputs include returns, moving averages, RSI (14) and MACD (12, 26, 9).</p>
        <p>FinBERT scores positive, negative and neutral sentiment from article headlines and available lead text. MarketSense aggregates scores from qualifying exact-time articles over 1, 3 and 5 observed sessions for the hybrid models.</p>
        <p>XGBoost estimates the probability that the raw close rises over the next five observed market sessions. The model classifies the rise using its frozen threshold.</p>
        <h3>Chronological evaluation</h3>
        <p>The chronological split keeps later model test observations separate from training and validation. The reserved v2 test period had been inspected under the legacy methodology. Price inputs use completed daily bars. Historical replay uses archived publication timestamps. Operational B2 also requires verified coverage and timely collection, storage and scoring by the 17:00 PKT cutoff.</p>
        </details>
      </section>
      <section className="methodology-panel">
        <h2>Frozen test results</h2>
        <RequestState request={evaluation} label="model evaluation" />
        {report && <>
          <p>{number(report.test_rows)} test rows · {report.test_start} to {report.last_test_prediction_date}</p>
          <h3>Test ROC-AUC</h3>
          <EvaluationPlot reference={0.5} referenceLabel="0.50"
            rows={comparisonModels.map(([key]) => ({
              label: key, estimate: report.test[key].roc_auc, interval: report.test[key].roc_auc_ci95,
            }))} />
                <div className="historical-table-scroll" tabIndex={0} role="region" aria-label="Historical evaluation table">
            <table className="historical-table">
              <caption>Model performance on the historical test period</caption>
              <thead><tr><th scope="col">Model</th><th scope="col">Inputs</th>{metricColumns.map(([key, label]) => <th scope="col" key={key}>{label}</th>)}</tr></thead>
              <tbody>{comparisonModels.map(([key, label]) => (
                <tr key={key}><th scope="row">{key}</th><td>{label}</td>
                  {metricColumns.map(([metric]) => <td key={metric}>{fixed(report.test[key][metric], 4)}</td>)}</tr>
              ))}</tbody>
            </table>
          </div>
          <details className="methodology-details">
            <summary>Per-model intervals and confusion matrices</summary>
            <div className="historical-table-scroll" tabIndex={0} role="region" aria-label="Historical evaluation table"><table className="historical-table">
              <caption>95% confidence intervals and counts by actual class</caption>
              <thead><tr><th scope="col">Model</th><th scope="col">ROC-AUC interval</th><th scope="col">Balanced accuracy interval</th>
                <th scope="col">Actual down/flat · predicted down/flat, up</th><th scope="col">Actual up · predicted down/flat, up</th></tr></thead>
              <tbody>{comparisonModels.map(([key]) => {
                const metrics = report.test[key];
                return <tr key={key}><th scope="row">{key}</th>
                  <td>[{metrics.roc_auc_ci95.map((value) => fixed(value, 4)).join(', ')}]</td>
                  <td>[{metrics.balanced_accuracy_ci95.map((value) => fixed(value, 4)).join(', ')}]</td>
                  {metrics.confusion_matrix.map((row, index) => <td key={index}>{row.map(number).join(' / ')}</td>)}
                </tr>;
              })}</tbody>
            </table></div>
          </details>
          <details className="methodology-details">
            <summary>Paired model comparisons and uncertainty</summary>
          <h3>Statistical uncertainty</h3>
          <p>Paired ROC-AUC differences use E0 as the reference. The 95% intervals quantify uncertainty on the historical test period.</p>
          <EvaluationPlot reference={0} referenceLabel="0.00"
            rows={report.paired.map((row) => ({ label: `${row.model} vs. ${row.reference}`, estimate: row.delta_roc_auc, interval: row.ci95 }))} />
          <div className="historical-table-scroll" tabIndex={0} role="region" aria-label="Historical evaluation table">
            <table className="historical-table">
              <caption>Paired differences against E0</caption>
              <thead><tr><th scope="col">Comparison</th><th scope="col">Δ ROC-AUC</th><th scope="col">95% interval</th><th scope="col">p-value</th><th scope="col">Replicates</th></tr></thead>
              <tbody>{report.paired.map((row) => (
                <tr key={row.model}><th scope="row">{row.model} vs. {row.reference}</th><td>{signed(row.delta_roc_auc, 4)}</td>
                  <td>[{row.ci95.map((value) => fixed(value, 4)).join(', ')}]</td><td>{fixed(row.p_value, 4)}</td><td>{row.replicates}</td></tr>
              ))}</tbody>
            </table>
          </div>
          <p>Both paired intervals include zero. Sentiment did not demonstrate a reliable predictive improvement on this historical test period.</p>
          </details>
        </>}
      </section>
      <section className="methodology-panel">
        <h2>Explainability and limitations</h2>
        <p>Individual SHAP contributions show how the observed features shift a prediction in raw log-odds relative to the baseline. They cannot establish causation.</p>
        {evaluation.data && <ul>{evaluation.data.research_limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>}
        <p>The models have limited historical predictive reliability and are intended for academic decision support.</p>
      </section>
    </div>
  );
}

function currentLocation() {
  return (window.location.pathname.replace(/\/+$/, '') || '/') + window.location.search;
}

export default function App() {
  const [location, setLocation] = useState(currentLocation);
  const [menuOpen, setMenuOpen] = useState(false);
  const [path, search] = location.split('?');
  const activePage = menuItems.find((item) => item.href === path);
  const selection = new URLSearchParams(search).get('symbol')?.trim().toUpperCase();
  const health = useApi(path === '/market' || path === '/stocks' ? '/health' : null);
  const universe = useApi(['/', '/market', '/stocks', '/news'].includes(path) ? '/stocks' : null);

  useEffect(() => {
    const onPop = () => { setLocation(currentLocation()); setMenuOpen(false); };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  useEffect(() => {
    document.title = activePage ? activePage.name + ' | MarketSense' : 'MarketSense | PSX Research';
  }, [activePage]);

  function navigate(href, focus = true) {
    if (currentLocation() !== href) {
      window.history.pushState(null, '', href);
      setLocation(currentLocation());
    }
    setMenuOpen(false);
    if (focus) {
      window.scrollTo(0, 0);
      document.getElementById('main-content')?.focus({ preventScroll: true });
    }
  }

  function followInternal(event) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const href = event.target.closest('a')?.getAttribute('href');
    if (!href || !/^\/(?!\/)/.test(href)) return;
    event.preventDefault();
    navigate(href);
  }

  return <div className="app-layout" onClick={followInternal}>
    <a className="skip-link" href="#main-content">Skip to content</a>
    <header className="site-header">
      <div className="site-header-inner">
        <a className="logo" href="/" aria-label="MarketSense home"><span className="logo-icon"><Icon path="M3 17l5-5 4 3 8-9M15 6h5v5" /></span>MarketSense</a>
        <button className="secondary-btn menu-toggle" type="button" aria-expanded={menuOpen} aria-controls="main-navigation" onClick={() => setMenuOpen(!menuOpen)}>
          <Icon path={menuOpen ? 'M6 6l12 12M18 6L6 18' : 'M4 6h16M4 12h16M4 18h16'} /> Menu
        </button>
        <nav id="main-navigation" className={menuOpen ? 'site-nav open' : 'site-nav'} aria-label="Main navigation">
          {menuItems.map(({ name, href }) => <a key={href} href={href} aria-current={path === href ? 'page' : undefined}>{name}</a>)}
        </nav>
      </div>
    </header>
    <main className="main-content" id="main-content" tabIndex={-1}>
      {path === '/' && <Landing universe={universe} navigate={navigate} />}
      {path === '/market' && <Overview health={health} universe={universe} />}
      {path === '/stocks' && <StockAnalysis universe={universe} health={health} selection={selection} navigate={navigate} />}
      {path === '/news' && <NewsSentiment universe={universe} />}
      {path === '/methodology' && <Methodology />}
      {path !== '/' && !activePage && <div className="dashboard-content"><h1>Page unavailable</h1><p><a href="/">Return to MarketSense</a></p></div>}
    </main>
    <footer className="site-footer"><div className="site-footer-inner">
      <div><strong>MarketSense</strong><p>FYP-I academic research project for the Pakistan Stock Exchange.</p><p>For education and research. No investment advice.</p></div>
      <nav aria-label="Footer navigation">{menuItems.map(({ name, href }) => <a key={href} href={href}>{name}</a>)}</nav>
    </div></footer>
  </div>;
}
