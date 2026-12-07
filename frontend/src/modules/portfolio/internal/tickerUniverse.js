// frontend/src/modules/portfolio/internal/tickerUniverse.js
//
// Mirrors ai-service/modules/market_data/internal/universe.py (the single source of truth).
// Display metadata only: the frontend never decides what is fetchable, it offers what the
// backend already supports. There is no shared source across Python and JS in this stack, so
// a change to the backend registry needs a matching edit here (a backend test pins the
// size and the class list).
//
// `kind: 'index'` marks a price index (points, not a currency amount).

export const ASSET_CLASSES = [
  { id: 'india_equity', label: 'India equity' },
  { id: 'us_equity', label: 'US equity' },
  { id: 'intl_equity', label: 'International equity' },
  { id: 'bonds', label: 'Government bonds' },
  { id: 'gold', label: 'Gold' },
];

export const TICKER_UNIVERSE = [
  { ticker: '^BSESN', label: 'S&P BSE Sensex (index)', assetClass: 'india_equity', currency: 'INR', kind: 'index' },
  { ticker: 'RELIANCE.NS', label: 'Reliance Industries', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'TCS.NS', label: 'Tata Consultancy Services', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'INFY.NS', label: 'Infosys', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'HDFCBANK.NS', label: 'HDFC Bank', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'ICICIBANK.NS', label: 'ICICI Bank', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'HINDUNILVR.NS', label: 'Hindustan Unilever', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'ITC.NS', label: 'ITC', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'LT.NS', label: 'Larsen & Toubro', assetClass: 'india_equity', currency: 'INR' },
  { ticker: 'SPY', label: 'SPDR S&P 500 ETF', assetClass: 'us_equity', currency: 'USD' },
  { ticker: 'QQQ', label: 'Invesco QQQ (Nasdaq-100)', assetClass: 'us_equity', currency: 'USD' },
  { ticker: 'EFA', label: 'iShares MSCI EAFE (developed ex-US)', assetClass: 'intl_equity', currency: 'USD' },
  { ticker: 'EEM', label: 'iShares MSCI Emerging Markets', assetClass: 'intl_equity', currency: 'USD' },
  { ticker: 'TLT', label: 'iShares 20+ Year Treasury Bond', assetClass: 'bonds', currency: 'USD' },
  { ticker: 'IEF', label: 'iShares 7-10 Year Treasury Bond', assetClass: 'bonds', currency: 'USD' },
  { ticker: 'GLD', label: 'SPDR Gold Shares', assetClass: 'gold', currency: 'USD' },
];

const BY_TICKER = Object.fromEntries(TICKER_UNIVERSE.map((t) => [t.ticker, t]));

export const assetMeta = (ticker) => BY_TICKER[ticker] ?? null;
export const assetClassLabel = (ticker) =>
  ASSET_CLASSES.find((c) => c.id === BY_TICKER[ticker]?.assetClass)?.label ?? null;

// [{ id, label, assets: [...] }] in display order, for grouped pickers.
export const GROUPED_UNIVERSE = ASSET_CLASSES.map((c) => ({
  ...c,
  assets: TICKER_UNIVERSE.filter((t) => t.assetClass === c.id),
}));
