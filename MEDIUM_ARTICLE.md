# How We Built a Fake Taka Detector That Refuses to Guess

*Most software is eager to give you an answer. Ours is trained — by design — to say “I’m not sure” when it should.*

---

## The moment every cashier dreads

Imagine it’s 4:45 pm on a busy day. The counter queue is long. A customer hands you a crumpled 1,000-taka note, worn soft from circulation, with a pen mark someone made months ago. You hold it up to the light. You rub the portrait. You scribble on it with the UV pen. The ink glows… probably normal? The watermark looks right… probably?

That little word — *probably* — is where the trouble lives.

Bangladesh runs heavily on cash. Small shops, bank branches, agents, transport counters. Fake notes don’t announce themselves; the convincing ones survive casual checks, and when they’re caught later, the loss lands on whoever accepted them. The traditional tools help, but they ask a lot of a busy human: a UV pen only checks one trick, experience only comes after mistakes, and the big sorting machines that banks dream about are expensive packages where the decision happens inside a black box you cannot audit.

We asked a different question: **what if the counter itself had a patient, evidence-based second opinion — one that looks at the note through seven different senses, shows its working, and honestly says “please get a supervisor” when the evidence isn’t good enough?**

That question became **BankNoteAI**, our fake-currency detection system. This article is the full story: the problem, what we discovered, how the system works (in plain language), what it honestly can and can’t do today, and how you can try it.

## Why this problem is harder than “train an AI on photos”

Three walls stand in front of anyone attempting this in Bangladesh:

**1. There was almost no honest training data.** Until very recently, there was *no public dataset* of genuine vs. counterfeit Bangladeshi taka. You cannot train a detector on notes you cannot legally obtain. The breakthrough came from **JaalTaka** (Data in Brief, 2025, CC BY 4.0): 802 genuine notes collected from Sonali, Agrani and Rupali Banks, and 588 counterfeit notes supplied by RAB — captured as close-up photos of six security regions per note, worn and stained and marked just like real circulation. It’s the first public benchmark of its kind in the country, and it made this project possible.

**2. The famous accuracy trap.** JaalTaka’s authors report up to 98.9% accuracy. But here’s the catch we discovered: the dataset started with 649 physical notes and augmented them into 1,390. If you split randomly — as most quick demos do — copies of the *same physical note* end up in both training and testing. It’s like photocopying one exam paper, putting one copy in the practice pile and the other in the exam, then celebrating when the student “generalises.” Our trainer therefore splits by note, audits near-duplicates with a perceptual fingerprint, and reports **both** numbers: raw and de-duplicated. The de-duplicated result — 164 out of 164 held-out notes correct — is the one we trust, and even then we keep the raw number beside it for honesty.

**3. A photo is not a banknote.** Security features live in ultraviolet ink, infrared response, transmitted light, magnetic ink and paper thickness — things a phone camera simply cannot see. Any system that claims “fake or real?” from one RGB photo is guessing with confidence. Ours refuses to guess: each channel is verified only against its own evidence, and missing evidence escalates to a human.

## Meet the system in one picture

```
   Taka scanner ──► Scanner Agent (branch PC) ──► Central BankNoteAI
   (7 channels)      bundle files on disk          AI models + decision engine
                          │                                  │
                          ├── live result over WebSocket ◄───┤
                          └── bundle archive over FTP        └── Blazor portal (EN/বাংলা)
```

Think of it as a careful medical workflow. The **scanner agent** is the nurse at the counter: it examines the note thoroughly, files neat lab reports, and sends them to the doctor. The **central system** is the doctor: it runs the tests, weighs the evidence, and gives a verdict. And just like medicine, our system *screens* — it does not issue final legal judgements. A `SUSPECT` verdict means “retain this note and escalate,” exactly like a screening test sending you to a specialist.

## Seven senses, one note

Your eyes are wonderful, but a banknote hides its secrets in physics. The scanner captures seven channels in one pass:

- **RGB front & back** — colour, print, portraits, serial numbers (read by Bangla + English OCR).
- **UV** — markings that only appear under ultraviolet light; counterfeiters rarely replicate them well.
- **Infrared** — patterns invisible to us, visible to IR sensors.
- **Transmitted light** — hold-the-note-to-the-light checks: watermarks and security threads.
- **Magnetic ink** — a numeric fingerprint, read as measurements, never faked as an image.
- **Thickness** — counterfeit paper often feels wrong before it looks wrong; measured in micrometres.

Each channel is stored with a calibration ID and a SHA-256 fingerprint, so “which device, calibrated when, exactly what bytes” is never a matter of opinion.

## From counter to brain in about four seconds

Here is a single note’s journey:

1. **Capture.** The agent — a small, dependency-free program we built for branch PCs — pulls all seven channels from the scanner.
2. **File it.** Before any network call, it writes a local bundle: a `manifest.json` data file, a `measurements.json` for the numeric channels, and the five channel images. Power cut? Network down? The evidence is safe on disk and will retry later.
3. **Analyse.** The bundle uploads to the central system over the capture API: one session, one frame per channel, measurements with calibration IDs. The pipeline then verifies each feature **only on its own channel** — UV features against the UV frame, magnetic bands against the magnetic numbers.
4. **Decide.** The deterministic decision engine weighs mandatory evidence. All pass? `PASS`. A mandatory check fails? `SUSPECT` — keep the note, call a supervisor. Evidence blurry or missing? `RESCAN` or `REVIEW` — retake the photo or ask a human. The software structurally *cannot* pass a note on missing evidence.
5. **Report back.** The verdict returns instantly over a WebSocket — no polling, no refreshing — and the whole bundle is archived to the central evidence drop over FTP, uploaded as temporary files and atomically renamed so nobody ever sees a half-finished bundle.

At the counter, the operator never sees a cryptic code. They see plain language:

| System verdict | What the operator sees | What to do |
|---|---|---|
| PASS | “Passed all checks — looks genuine” | Nothing. It’s saved automatically. |
| SUSPECT | “Suspect — may be a counterfeit note” | Keep it safe, show a supervisor, don’t give change for it. |
| REVIEW | “A human needs to check this note” | Supervisor reviews it from Decisions. |
| RESCAN | “Photo is not clear enough” | Retake: flat note, good light, whole note in frame. |
| UNSUPPORTED | “This note type is not supported yet” | Send for manual checking. |
| DEVICE_ERROR | “Device problem” | Check the connection, scan again. |

## The three AI brains

**The denomination reader** — “What note is this?” A MobileNetV3 classifier trained on the CC0 Bangla-Money dataset: **98.8%** on its held-out test set (329 of 333 notes). Useful, but only a reader — it never judges authenticity.

**The authenticity checker** — “Is it real?” Trained on JaalTaka’s six security-region views per note, it scores each view and aggregates them, so one worrying region can’t be averaged away by five good ones. Held-out accuracy: **99.05% raw, 100% after removing train near-duplicates**, and unchanged when we artificially brighten or darken the photos by 15%. When we pointed the same model at whole-note photos from a second, independent dataset, accuracy dropped to **85.8%** — which taught us (and now teaches every user) a real lesson: *right model, right framing*. Segment-trained weights demand segment views; that’s why the live system uses the multi-view path.

**The anomaly watchman** — a PaDiM model that learns what genuine notes look like and flags the unusual. It’s deliberately kept as supporting evidence: worn genuine notes must never be condemned for looking tired.

## Trust, engineered in

A detector nobody can trust is worse than none. So the boring parts matter most:

- **Signed models only.** Every AI bundle is Ed25519-signed; the server refuses unsigned or expired models.
- **Two-person rule.** A model or profile becomes active only when a *different* administrator approves it (maker–checker). Nobody ships a brain change alone.
- **Encrypted evidence.** Every image and measurement is stored encrypted and content-addressed; tampering changes the hash and breaks verification.
- **Tamper-evident diary.** Security events append to a hash-chained audit log — alter one old entry and the chain verification fails loudly.
- **Fail-closed, always.** No model? `UNAVAILABLE`. No calibration? Rejected. Unknown design? `UNSUPPORTED`. The system would rather ask for help than guess.

## We tested it like skeptics

Because honesty is the product, we tested the unglamorous paths:

- **Live API:** real held-out JaalTaka notes uploaded through the multi-view endpoint — genuine notes passed their evidence checks, counterfeits escalated to `SUSPECT`. Eight for eight.
- **Scanner simulation:** our simulated device captured all seven channels, wrote the bundle, got a central decision, received the same decision pushed over WebSocket, and archived the bundle over FTP — files verified on the server, no partial uploads left behind.
- **Failure drills:** broken connections leave bundles spooled for retry; bad device keys are refused; the automated suite (240+ checks) guards the decision rules so “must never PASS on missing evidence” stays literally true in code.

## What it doesn’t do — yet

We’d rather tell you now: the authenticity model covers **500 and 1,000 taka only** (that’s what JaalTaka contains), counterfeits came from one source, and the scanner integration is proven against our simulated device — not yet against a qualified production sorter, which is exactly the pilot phase our roadmap targets next (vendor raw-data access, calibration discipline, SFTP instead of FTP, segment-view capture from real hardware). Until independent verification signs off, this is a screening system for supervised counters — a very good second opinion, not a final court.

## Who this helps

- **Counter staff** get a clear answer and a clear next step, in English or বাংলা, in seconds.
- **Supervisors** get an exception queue of only the notes that truly need human eyes.
- **Branch managers** get per-device, per-user evidence — every decision replayable from its stored evidence.
- **Customers** get fewer wrongful rejections and fewer disputes, because “the machine said so” now comes with receipts.

## Try it yourself

The full system — backend, portal, scanner agent, trainers and measured reports — is open on GitHub:

**github.com/hasanmonsur/Fake-Currency-Detection-System**

Clone it, run the simulated scanner against a local central, and watch a note travel from seven channels to one honest verdict. Then tell us where it hesitates — because a system that knows when to say *“I’m not sure”* is exactly the kind worth building for money.

---

*BankNoteAI is a research-grade screening platform built in Bangladesh for Bangladeshi taka. Screening only — final authenticity determinations remain with qualified humans and institutions.*

**Tags:** Artificial Intelligence · Fintech · Banking · Bangladesh · Computer Vision
