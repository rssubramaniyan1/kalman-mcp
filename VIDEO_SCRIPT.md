# YouTube Trailer Script: *LICENSE TO FILTER* (James Bond × Aura Reply)

**Target Length:** ~1 min 45 sec (tight cinematic trailer pacing)  
**Vibe:** Deadpan, high-stakes **007 Q-Branch spy trailer** (orchestral brass stings, ticking clock, crisp minimal math overlays) constantly undercut by **Aura Reply** roasting the tracking bot like a ruthless friend, a hyped sports announcer, and a dry cricket umpire.

---

## Pre-Recording Setup (2 Minutes)
1. Start the app: `.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000`
2. Open `http://127.0.0.1:8000` at 1920×1080 (browser zoom `110%` so the canvas dots and Aura Reply cards look crisp on YouTube).
3. Keep `Q` at default (`15,000`) and `R` at default (`225`).
4. Optional royalty-free music bed: tense spy brass / muted bassline (`0:00–0:55`), record-scratch / dead silence beat on the first roast (`0:56`), then triumphant Bond-theme swell for the finale (`1:10–1:45`).

---

## Scene-by-Scene Shot List & Voiceover

### SCENE 1 — THE COLD OPEN (`0:00 – 0:15`)
- **[SFX / MUSIC]** Deep sub-bass *BWAAAM*. Slow ticking stopwatch.
- **[VISUAL]** Close-up screen recording of the canvas. Slowly glide **You** (the dark ink dot) across the dot-grid while **Bot's Blurry Guess** (faint terracotta dots) scatters around you like terrible paparazzi photos, and **Bot's Brain** (cobalt dot + translucent uncertainty halo) smoothly locks on.
- **[ON-SCREEN TITLE]** `MI6 // Q-BRANCH CLASSIFIED`
- **[VOICEOVER — deadpan British spy narrator]**
  > *"In a world of blurry sensors… noisy radar… and questionable life choices… one algorithm was sworn to track every move you make."*
  > *(Beat. Dramatic brass hit.)*
  > *"Its name is Filter. **Kalman Filter.**"*

---

### SCENE 2 — Q-BRANCH BRIEFING: THE MATH (`0:15 – 0:42`)
- **[SFX / MUSIC]** Crisp spy-tech pulse, subtle click-clack telemetry sounds as each equation fades in next to the live canvas.
- **[VISUAL]** Move the cursor in a clean straight line so the **teal dashed 0.5s line ("Where It Thinks You're Going")** stretches cleanly ahead of the dot.
- **[ON-SCREEN MATH OVERLAY 1]**
  $$\mathbf{x}_k = \begin{bmatrix} x & y & v_x & v_y \end{bmatrix}^T \qquad \hat{\mathbf{x}}_{k|k-1} = F(\Delta t)\,\mathbf{x}_{k-1}$$
- **[VOICEOVER — Q-Branch briefing]**
  > *"Four secret states: position and velocity—`x`, `y`, `vx`, `vy`. Every sixteen milliseconds, the bot makes a two-step gamble. First: **Predict**—assuming you'll keep gliding straight ahead, projecting half a second into the future."*
- **[VISUAL]** Hover over the two sliders: **Panic Mode (`Q`)** and **Blurry Eyes (`R`)**.
- **[ON-SCREEN MATH OVERLAY 2]**
  $$P_{k|k-1} = F P F^T + \mathbf{Q}(\Delta t) \qquad K = P_{k|k-1} H^T (H P_{k|k-1} H^T + \mathbf{R})^{-1}$$
- **[VOICEOVER]**
  > *"Second: **Update**—blending its own momentum against its blurry eyesight using the Kalman Gain `K`. Two dials decide its fate: **Q**—Panic Mode, how fast it accepts that you turned—and **R**—Blurry Eyes, how much it distrusts a bad sighting."*

---

### SCENE 3 — THE CHASE & THE DOUBLE-CROSS (`0:42 – 0:58`)
- **[SFX / MUSIC]** Strings accelerate! Heartbeat drum loop.
- **[VISUAL]** Click **Record Run**.
  1. Glide straight right for 2.5 seconds (bot locks on cleanly).
  2. Whip a brutal **180-degree fake-out** back left! Watch **Bot's Brain** sail right past the turn while the dashed prediction arrow points completely the wrong way.
  3. Glide straight for 1.5 seconds, then tap **`Space`** (**Inject Glitch**) — a wild measurement dot flashes 180 px away!
  4. Click **Stop & Save** (`s_01` badge appears).
- **[ON-SCREEN MATH OVERLAY 3]**
  $$\sigma_{\text{innovation}} = \sqrt{d^T S^{-1} d}$$
- **[VOICEOVER — intense trailer whisper]**
  > *"A 180-degree evasive maneuver… followed by a decoy signal. To tell a real escape from a fake sensor glitch, the agent computes the innovation residual—$\sqrt{d^T S^{-1} d}$. Now… let's see what headquarters thinks."*

---

### SCENE 4 — RECORD SCRATCH: ENTER AURA REPLY (`0:58 – 1:22`)
- **[SFX / MUSIC]** *RECORD SCRATCH!* Spy music cuts out completely.
- **[VISUAL]** Zoom onto the right-hand **Aura Reply** pane. Ensure **`Sarcastic Friend`** pill is active. Click the dark **`Roast this replay`** button.
- **[VISUAL]** Wait 2 seconds as the spinner runs → **Highlighted Aura Reply Roast Card** pops in with the exact `px` and `ms` numbers!
- **[VOICEOVER — switches to cheeky Sarcastic Friend reading the actual roast card]**
  > *"Wait… this isn't M. This is **Aura Reply**."*
  > *(Reads the generated roast card aloud, e.g.:)*
  > *"‘You pulled a 180 at 2.5 seconds and this bot kept jogging into another zip code—overshooting by 46 pixels and taking 352 milliseconds to realize you left. Turning up Panic Mode shaved 192 milliseconds off its recovery, though now it twitches 2.8 pixels on straight lines like it slammed three espressos.’"*
- **[VISUAL]** Click **`Show the nerdy math & tool calls (3)`** to expand the drawer! Slowly scroll past the 3 real MCP tool cards:
  1. `run_kalman_replay` (`s_01` → `r_01`)
  2. `inspect_jukes` (highlight `juke_events` vs. `measurement_spikes` — `180°` turn vs. `10.4σ` glitch!)
  3. `compare_qr_settings` (`r_01` → `r_02` with signed deltas)
- **[VOICEOVER — back to proud Bond narrator]**
  > *"Zero hallucinated numbers. Every roast is backed by three live MCP tools—evaluating the baseline, separating real fake-outs from blurry glitches, and A/B-testing a better tune on the exact same footage."*

---

### SCENE 5 — THE MULTI-TURN COMEBACK (`1:22 – 1:40`)
- **[SFX / MUSIC]** Bond brass theme swells back in!
- **[VISUAL]**
  1. Click the **`Cricket Umpire`** tone pill!
  2. Type into the follow-up box: **`Make it less twitchy on straight lines`** and hit **Send**.
  3. The agent reuses `s_01` and `r_01`, calls `compare_qr_settings` with an intermediate `Q` (`r_03`), and delivers a deadpan Cricket Umpire verdict (*"Appeal upheld… calm, composed, and not out."*).
  4. Click **`Apply r_03 to sliders`**, then click **`Copy Roast`** (`Copied!` green flash).
  5. Move the cursor on the canvas and pull one more crisp 180° juke—now **Bot's Brain** snaps around tightly!
- **[VOICEOVER — triumphant Bond narrator]**
  > *"One follow-up. Same replay. Half the straight-line wobble. One hundred and twenty-eight milliseconds faster on the turn. And if you need dramatic play-by-play…"*
- **[VISUAL]** Quick 2-second flash of clicking **`Sports Commentator`** pill!

---

### SCENE 6 — OUTRO CARD (`1:40 – 1:48`)
- **[SFX / MUSIC]** Classic final Bond brass chord + electric guitar twang.
- **[VISUAL]** Clean title card over the live canvas trails:
  - **KALMAN PHYSICS SANDBOX × AURA REPLY**
  - *4-State Kalman Filter · 3 Custom MCP Tools · 3 Roast Personas*
  - `github.com/<your-username>/kalman-mcp`
- **[VOICEOVER — deadpan]**
  > *"Out-juke the math. Roast the bot. Coming soon to a browser near you."*
