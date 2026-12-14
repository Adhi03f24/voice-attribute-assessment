# Setup — pointing Gemini CLI at your assessment key

You've been given a personal API key and a base URL in your invitation email. All of your
AI usage for this assessment must go through them — that's how we observe your session, and
it's also what keeps the assessment fair for everyone.

Your key has a budget and a time window (it expires ~6 hours after you start). You won't hit
the budget doing normal work; it's just there so a runaway loop can't cost anyone a fortune.

> **Important:** the gateway serves one model — **`gemini-4-hydrogen`**. You must run the CLI
> with that model (the commands below do this). Any other model name will return a 404.

## 1. Install Gemini CLI

```bash
npm install -g @google/gemini-cli
# or: npx https://github.com/google-gemini/gemini-cli
```

## 2. Point it at our gateway

The CLI talks to a Gemini-compatible gateway. Set these in your shell before launching it
(values are in your invite email):

```bash
export GEMINI_API_KEY="sk-...your-assessment-key..."      # from your invite email
export GOOGLE_GEMINI_BASE_URL="https://llm-gateway.dialflo.ai"
export GEMINI_MODEL="gemini-4-hydrogen"
```

Then, from inside the cloned repo, launch the CLI **pinned to `gemini-4-hydrogen`** (the `-m`
flag is what guarantees it — don't skip it):

```bash
gemini -m gemini-4-hydrogen
```

and start working. The CLI will read the repo, let you edit files, run commands, and iterate —
all routed through your key.

## 3. Sanity check

A quick way to confirm the key + gateway work before you dive in:

```bash
curl -s https://llm-gateway.dialflo.ai/v1/chat/completions \
  -H "Authorization: Bearer $GEMINI_API_KEY" \
  -H "content-type: application/json" \
  -d '{"model":"gemini-4-hydrogen","messages":[{"role":"user","content":"reply with: ready"}]}'
```

If you see a normal response, you're good to go.

## Trouble?

- **401 / invalid key** — double-check you copied the whole key from the email, including the `sk-` prefix.
- **404 / "model not found"** — you're not on `gemini-4-hydrogen`. Launch with `gemini -m gemini-4-hydrogen`; that's the only model the gateway serves.
- **Key expired** — the window is ~6 hours from first use; if you need more time, reply to the invite email.
- **CLI can't reach the base URL** — make sure `GOOGLE_GEMINI_BASE_URL` has no trailing slash and you're online.

Reply to the invitation email if anything's blocking you — we'd rather fix it than have you lose time.
