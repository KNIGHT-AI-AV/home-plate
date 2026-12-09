// Same-origin proxy for the catalog API, so the site and the command line use one public address.
// The catalog Worker is reached through a service binding (CATALOG), or CATALOG_UPSTREAM as a fallback.
// Only GET and HEAD pass through, and nothing about the visitor is forwarded: no cookies, no IP
// headers, no query beyond what the API itself defines.
const PASS = ["content-type", "etag", "cache-control", "retry-after", "access-control-allow-origin"];

export async function onRequest({ request, env }) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("method not allowed", { status: 405, headers: { allow: "GET, HEAD" } });
  }
  const url = new URL(request.url);
  const headers = new Headers({ accept: "application/json", "user-agent": "homeplate-site-proxy" });
  const inm = request.headers.get("if-none-match");
  if (inm) headers.set("if-none-match", inm);
  let r;
  if (env && env.CATALOG) {
    r = await env.CATALOG.fetch(new Request(`https://catalog${url.pathname}${url.search}`, { method: request.method, headers }));
  } else if (env && env.CATALOG_UPSTREAM) {
    r = await fetch(env.CATALOG_UPSTREAM.replace(/\/$/, "") + url.pathname + url.search, { method: request.method, headers });
  } else {
    return new Response(JSON.stringify({ error: "catalog backend not configured" }), { status: 503, headers: { "content-type": "application/json" } });
  }
  const out = new Headers();
  for (const h of PASS) {
    const v = r.headers.get(h);
    if (v) out.set(h, v);
  }
  return new Response(r.body, { status: r.status, headers: out });
}
