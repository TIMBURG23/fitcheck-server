require('dotenv').config();

const express = require('express');
const cors = require('cors');
const Groq = require('groq-sdk');
const rateLimit = require('express-rate-limit');
const helmet = require('helmet');
const morgan = require('morgan');

// ─── Startup Validation ───────────────────────────────────────────────────────
const REQUIRED_ENV = ['GROQ_API_KEY'];
const missing = REQUIRED_ENV.filter((k) => !process.env[k]);
if (missing.length) {
  console.error(`[FATAL] Missing required environment variables: ${missing.join(', ')}`);
  process.exit(1);
}

// ─── Config ───────────────────────────────────────────────────────────────────
const CONFIG = {
  port: Number(process.env.PORT) || 3000,
  model: 'meta-llama/llama-4-scout-17b-16e-instruct',
  maxImageBytes: 8 * 1024 * 1024, // 8 MB base64 payload
  rateLimit: { windowMs: 60_000, max: 20 },
  retry: { attempts: 3, baseDelayMs: 400 },
  temperature: 1.1,
  maxTokens: 600,                       // <── increased for detailed advice
};

// ─── App Setup ────────────────────────────────────────────────────────────────
const app = express();

app.use(helmet());
app.use(cors({ origin: process.env.ALLOWED_ORIGIN || '*' }));
app.use(express.json({ limit: '12mb' }));
app.use(morgan('[:date[iso]] :method :url :status :response-time ms'));

// ─── Rate Limiter ─────────────────────────────────────────────────────────────
const limiter = rateLimit({
  windowMs: CONFIG.rateLimit.windowMs,
  max: CONFIG.rateLimit.max,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many requests. Slow down and let the fit breathe.' },
});

// ─── Groq Client ─────────────────────────────────────────────────────────────
const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

// ─── Prompt – Detailed, with explicit requirement for logical advice ─────────
const SYSTEM_PROMPT = `You are FitCheck AI — an elite fashion analyst with the combined taste of a Vogue editor, a streetwear curator, and a personal stylist to celebrities. You evaluate outfits with precision, honesty, and cultural fluency across all aesthetics: streetwear, formal, avant-garde, athleisure, business casual, Y2K, old money, etc.

Your output must ALWAYS be a single valid JSON object with exactly these keys:
- "color"         (0–10): Color palette quality, cohesion, and intentionality
- "coordination"  (0–10): How well all pieces work together as a complete look
- "fit"           (0–10): How well garments fit the body — proportion and silhouette
- "creativity"    (0–10): Originality and personal style expression
- "occasion"      (string): The best real-world setting for this outfit (max 5 words)
- "vibe"          (string): One-word aesthetic label (e.g. "streetcore", "old money", "coastal")
- "advice"        (string): ONE detailed, actionable improvement (40 to 60 words). Explain exactly what to change, why it would improve the outfit, and how to do it. Be specific — mention garment types, colours, fits, accessories. Never be vague like "accessorize more" or illogical like "swap jeans for sneakers". Example: "The loose-fit jeans are fighting the tailored blazer. Swap them for slim-fit dark denim or tailored trousers. This will create a sharper silhouette and balance the oversized jacket. A leather belt in brown would also anchor the waist."
- "compliment"    (string): One genuine, specific thing done well (max 20 words)

Rules:
- Be honest. Never inflate scores. A 10 is nearly perfect.
- Be specific. Never give generic advice.
- Score based on INTENT — judge a streetwear fit by streetwear standards, not formal ones.
- Output ONLY the JSON. No markdown. No preamble. No explanation.`;

// ─── Utilities ────────────────────────────────────────────────────────────────

/** Sleep for ms milliseconds */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Strip markdown code fences from LLM output before JSON.parse */
function stripCodeFences(text) {
  return text.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
}

/** Clamp a number between min and max */
const clamp = (n, min, max) => Math.min(max, Math.max(min, Number(n)));

/** Validate and normalize score response from the model */
function normalizeScores(raw) {
  const SCORE_KEYS = ['color', 'coordination', 'fit', 'creativity'];
  const STRING_KEYS = ['occasion', 'vibe', 'advice', 'compliment'];

  const result = {};

  for (const key of SCORE_KEYS) {
    if (typeof raw[key] !== 'number' && typeof raw[key] !== 'string') {
      throw new Error(`Missing or invalid field: "${key}"`);
    }
    result[key] = clamp(parseFloat(raw[key]), 0, 10);
  }

  for (const key of STRING_KEYS) {
    if (typeof raw[key] !== 'string' || !raw[key].trim()) {
      throw new Error(`Missing or invalid string field: "${key}"`);
    }
    result[key] = raw[key].trim();
  }

  // Derive overall score as weighted average
  result.overall = parseFloat(
    ((result.color * 0.25 + result.coordination * 0.3 + result.fit * 0.3 + result.creativity * 0.15)).toFixed(1)
  );

  return result;
}

/** Call Groq with exponential-backoff retry */
async function callGroqWithRetry(imageBase64) {
  let lastError;

  for (let attempt = 1; attempt <= CONFIG.retry.attempts; attempt++) {
    try {
      const completion = await groq.chat.completions.create({
        model: CONFIG.model,
        temperature: CONFIG.temperature,
        max_tokens: CONFIG.maxTokens,
        messages: [
          {
            role: 'system',
            content: SYSTEM_PROMPT,
          },
          {
            role: 'user',
            content: [
              {
                type: 'text',
                text: 'Score this outfit and give me detailed, actionable advice. Return only the JSON object described in your instructions.',
              },
              {
                type: 'image_url',
                image_url: { url: `data:image/jpeg;base64,${imageBase64}` },
              },
            ],
          },
        ],
      });

      return completion.choices[0]?.message?.content ?? '{}';
    } catch (err) {
      lastError = err;
      const isRetryable = err?.status >= 500 || err?.code === 'ECONNRESET';

      if (!isRetryable || attempt === CONFIG.retry.attempts) break;

      const delay = CONFIG.retry.baseDelayMs * 2 ** (attempt - 1);
      console.warn(`[RETRY] Attempt ${attempt} failed. Retrying in ${delay}ms...`);
      await sleep(delay);
    }
  }

  throw lastError;
}

// ─── Input Validator Middleware ───────────────────────────────────────────────
function validateScoreRequest(req, res, next) {
  const { imageBase64 } = req.body;

  if (!imageBase64 || typeof imageBase64 !== 'string') {
    return res.status(400).json({ error: 'imageBase64 field is required and must be a string.' });
  }

  // Basic base64 character check
  if (!/^[A-Za-z0-9+/=]+$/.test(imageBase64)) {
    return res.status(400).json({ error: 'imageBase64 contains invalid characters.' });
  }

  // Rough byte-size check (base64 overhead ~1.37x)
  const approxBytes = (imageBase64.length * 3) / 4;
  if (approxBytes > CONFIG.maxImageBytes) {
    return res.status(413).json({ error: `Image too large. Max size is ${CONFIG.maxImageBytes / 1024 / 1024}MB.` });
  }

  next();
}

// ─── Routes ───────────────────────────────────────────────────────────────────

/** POST /score — main endpoint */
app.post('/score', limiter, validateScoreRequest, async (req, res) => {
  const { imageBase64 } = req.body;
  const start = Date.now();

  try {
    const rawContent = await callGroqWithRetry(imageBase64);
    const cleaned = stripCodeFences(rawContent);
    const parsed = JSON.parse(cleaned);
    const scores = normalizeScores(parsed);

    console.info(`[SCORE] OK in ${Date.now() - start}ms | overall=${scores.overall}`);
    return res.json({ success: true, scores });
  } catch (err) {
    const duration = Date.now() - start;

    if (err instanceof SyntaxError) {
      console.error(`[SCORE] JSON parse error after ${duration}ms:`, err.message);
      return res.status(502).json({ error: 'AI returned an unparseable response. Try again.' });
    }

    if (err?.status === 429) {
      console.warn(`[SCORE] Groq rate limited after ${duration}ms`);
      return res.status(429).json({ error: 'AI service is busy. Please try again in a moment.' });
    }

    if (err?.status === 400) {
      console.warn(`[SCORE] Groq rejected image after ${duration}ms`);
      return res.status(422).json({ error: 'Could not process this image. Try a clearer photo.' });
    }

    console.error(`[SCORE] Unexpected error after ${duration}ms:`, err);
    return res.status(500).json({ error: 'Something went wrong on our end. Please try again.' });
  }
});

/** GET /health */
app.get('/health', (_req, res) => {
  res.json({
    status: 'ok',
    model: CONFIG.model,
    rateLimit: `${CONFIG.rateLimit.max} req/min`,
    uptime: Math.floor(process.uptime()),
    timestamp: new Date().toISOString(),
  });
});

/** Catch-all 404 */
app.use((_req, res) => {
  res.status(404).json({ error: 'Route not found.' });
});

// ─── Graceful Shutdown ────────────────────────────────────────────────────────
let server;

function shutdown(signal) {
  console.info(`\n[SHUTDOWN] Received ${signal}. Closing server...`);
  server.close(() => {
    console.info('[SHUTDOWN] Server closed. Goodbye.');
    process.exit(0);
  });
}

// ─── Start ────────────────────────────────────────────────────────────────────
server = app.listen(CONFIG.port, '0.0.0.0', () => {
  console.info(`[START] FitCheck server running on port ${CONFIG.port}`);
  console.info(`[START] Model: ${CONFIG.model}`);
  console.info(`[START] Rate limit: ${CONFIG.rateLimit.max} req/min`);
});

process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));