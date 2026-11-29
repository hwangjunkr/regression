/*
 * AI 대화 페이지(chat.html)의 중간 서버. Cloudflare Workers에서 돌아감.
 *
 * 하는 일
 *  1. 이 사이트(hwangjunkr.github.io)에서 온 요청만 받음
 *  2. 글 길이와 대화 수를 제한함
 *  3. Workers AI의 Gemma 4 26B A4B에 질문을 넘기고, 답을 한 조각씩 그대로 흘려보냄
 *  4. 모델이 내보내는 빈 생각 칸(<|channel>thought ... <channel|>)을 걸러 냄
 *
 * API 키가 없음. Workers AI는 계정에 묶인 "AI" 연결(binding)로 부르기 때문에,
 * 페이지에도 이 코드에도 비밀 값이 들어가지 않음.
 * 무료 요금제에서는 하루 10,000 Neurons를 넘으면 요청이 실패할 뿐 돈이 나가지 않음.
 */
const MODEL = "@cf/google/gemma-4-26b-a4b-it";
const ALLOW = ["https://hwangjunkr.github.io"];
const MAX_MSGS = 9;        // 시스템 글 1 + 최근 대화 4번(질문, 답)
const MAX_CHARS = 9000;    // 보낸 글 전체 길이
const MAX_OUT = 512;       // 답의 최대 토큰 수
const PER_MIN = 12;        // 한 사람(IP)이 1분에 보낼 수 있는 질문 수

const hits = new Map();
function limited(ip) {
  const now = Date.now(), list = (hits.get(ip) || []).filter(t => now - t < 60000);
  list.push(now); hits.set(ip, list);
  if (hits.size > 5000) hits.clear();
  return list.length > PER_MIN;
}

function json(obj, status, cors) {
  return new Response(JSON.stringify(obj), { status, headers: { ...cors, "content-type": "application/json; charset=utf-8" } });
}

/* 생각 칸과 특수 토큰을 걸러 냄. 아직 덜 들어온 태그 조각은 다음 조각이 올 때까지 잡아 둠. */
function clean(t) {
  t = t.replace(/<\|channel\|?>[\s\S]*?<\|?channel\|>/g, "");
  const open = t.search(/<\|channel/);
  if (open >= 0) t = t.slice(0, open);
  t = t.replace(/<\|?(turn|end_of_turn|eos|bos)[^>]*>/g, "");
  t = t.replace(/<\|?[a-z_]*\|?$/i, "");
  return t.replace(/^\s+/, "");
}

export default {
  async fetch(req, env) {
    const origin = req.headers.get("Origin") || "";
    const ok = ALLOW.includes(origin);
    const cors = {
      "Access-Control-Allow-Origin": ok ? origin : ALLOW[0],
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Access-Control-Max-Age": "86400",
      "Vary": "Origin",
    };
    if (req.method === "OPTIONS") return new Response(null, { status: ok ? 204 : 403, headers: cors });
    if (req.method === "GET") return json({ ok: true, model: MODEL }, 200, cors);
    if (req.method !== "POST") return json({ error: "method" }, 405, cors);
    if (!ok) return json({ error: "origin" }, 403, cors);
    if (limited(req.headers.get("CF-Connecting-IP") || "?")) return json({ error: "busy" }, 429, cors);

    let body;
    try { body = await req.json(); } catch { return json({ error: "json" }, 400, cors); }
    const raw = Array.isArray(body && body.messages) ? body.messages : [];
    const messages = raw
      .filter(m => m && ["system", "user", "assistant"].includes(m.role) && typeof m.content === "string")
      .map(m => ({ role: m.role, content: m.content.slice(0, MAX_CHARS) }))
      .slice(-MAX_MSGS);
    const size = messages.reduce((a, m) => a + m.content.length, 0);
    if (!messages.length || messages[messages.length - 1].role !== "user") return json({ error: "empty" }, 400, cors);
    if (size > MAX_CHARS) return json({ error: "long" }, 413, cors);

    const t0 = Date.now();
    let upstream;
    try {
      upstream = await env.AI.run(MODEL, {
        messages,
        stream: true,
        max_completion_tokens: MAX_OUT,
        temperature: 0.3,
        top_p: 0.95,
        chat_template_kwargs: { enable_thinking: false },
      });
    } catch (e) {
      const m = String((e && e.message) || e);
      const quota = /4006|neuron|allocation|quota|limit/i.test(m);
      return json({ error: quota ? "quota" : "upstream", detail: m.slice(0, 200) }, quota ? 429 : 502, cors);
    }

    /* Workers AI의 스트림을 읽어, 페이지가 쓰기 쉬운 모양으로 바꿔 보냄
       data: {"t":"새로 나온 글"}            답 조각
       data: {"usage":{...},"ms":1234,"ttft":456}   끝날 때 한 번 */
    const enc = new TextEncoder(), dec = new TextDecoder();
    const { readable, writable } = new TransformStream();
    const w = writable.getWriter();
    const send = o => w.write(enc.encode("data: " + JSON.stringify(o) + "\n\n"));
    (async () => {
      let buf = "", full = "", shown = "", usage = null, ttft = 0;
      try {
        const rd = upstream.getReader();
        for (;;) {
          const { value, done } = await rd.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let i;
          while ((i = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (!data || data === "[DONE]") continue;
            let j; try { j = JSON.parse(data); } catch { continue; }
            if (j.usage) usage = j.usage;
            const c = j.choices && j.choices[0];
            const piece = typeof j.response === "string" ? j.response : (c && c.delta && typeof c.delta.content === "string" ? c.delta.content : "");
            if (!piece) continue;
            full += piece;
            const now = clean(full);
            if (now.length > shown.length && now.startsWith(shown)) {
              if (!ttft) ttft = Date.now() - t0;
              await send({ t: now.slice(shown.length) });
              shown = now;
            } else if (!now.startsWith(shown)) {
              await send({ r: now }); shown = now;
            }
          }
        }
        await send({ usage, ms: Date.now() - t0, ttft, model: MODEL });
      } catch (e) {
        await send({ error: "stream", detail: String((e && e.message) || e).slice(0, 200) });
      } finally {
        await w.write(enc.encode("data: [DONE]\n\n"));
        await w.close();
      }
    })();
    return new Response(readable, { headers: { ...cors, "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-store" } });
  },
};
