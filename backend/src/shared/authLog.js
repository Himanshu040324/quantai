// Single place that records WHY a 401 was produced, so an intermittent one can be traced.
// Logs the source and path only: never tokens, emails or request bodies.
function logAuthFailure(source, req, detail) {
  // eslint-disable-next-line no-console
  console.warn(
    `[auth-401] source=${source} ${req?.method ?? '-'} ${req?.originalUrl ?? '-'}` +
      (detail ? ` detail=${detail}` : '') +
      ` at=${new Date().toISOString()}`,
  );
}

module.exports = { logAuthFailure };
