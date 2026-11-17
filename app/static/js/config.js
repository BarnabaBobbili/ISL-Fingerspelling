/* Where the recognition back end lives.
   Empty (default): same origin as the page (python app/server.py serves everything).
   Set <meta name="isl-api" content="https://..."> (done at build time for Vercel) when the back end is hosted elsewhere. */
const meta = document.querySelector('meta[name="isl-api"]');
export const API = ((meta && meta.content) || '').trim().replace(/\/$/, '');
export const WS_BASE = API ? API.replace(/^http/, 'ws') : `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}`;
