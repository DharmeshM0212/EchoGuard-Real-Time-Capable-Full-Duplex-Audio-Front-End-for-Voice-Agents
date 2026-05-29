# EchoGuard: Real-Time-Capable Full-Duplex Audio Front-End for Voice Agents

EchoGuard is a real-time-capable speech front-end for full-duplex voice-agent systems. It suppresses far-end speaker echo, stabilizes user barge-in detection, and improves downstream ASR robustness when the system must listen while it is also speaking.

The front-end is packaged as a reusable Python module and is designed to sit before downstream speech components such as ASR, speech translation, real-time voice agents, call-center intelligence systems, or conversational AI pipelines.

```text
raw microphone + far-end reference
        ↓
EchoGuard
        ↓
cleaner user speech + barge-in state
        ↓
ASR / voice agent / speech AI system
```

---

## What “real-time-capable” means here

The current implementation is evaluated through a **file-based streaming simulation**. Audio is read from WAV files, but the processing is organized around short frames, hop timing, latency measurement, and real-time-factor evaluation.

This means EchoGuard is not yet connected to a live microphone, WebRTC audio stream, or production audio callback. Instead, the repository evaluates whether the front-end processing itself is computationally fast enough and structurally suitable for real-time integration.

The current configuration uses:

```text
sample rate : 16 kHz
frame size  : 20 ms
hop size    : 10 ms
```

The measured real-time factor is:

```text
real-time factor = 0.059
```

A real-time factor below `1.0` means processing is faster than the audio duration. In this case:

```text
1 / 0.059 ≈ 17x faster than real time
```

So the project should be understood as:

```text
real-time-capable front-end
streaming-structured processing
file-based evaluation harness
not yet live audio integrated
```

In a live product, the same front-end logic would be placed inside an audio loop that receives a microphone frame and a far-end reference frame, then outputs cleaned speech and barge-in state to the downstream ASR or voice-agent runtime.

---

## Why this project matters

Modern voice-agent systems already combine strong ASR, low-latency inference, dialogue logic, streaming infrastructure, and high-quality speech generation. In production, however, the performance of those components still depends heavily on the quality and stability of the audio stream entering the system.

A full-duplex voice interface must listen while it is also playing speech through a speaker. That creates a difficult front-end problem: the microphone can contain both the human user and a delayed copy of the agent's own voice.

The captured microphone signal can contain:

```text
human user speech
+ delayed far-end speaker echo
+ room reflections
+ background noise
+ timing and streaming artifacts
```

If this front-end problem is not handled well, downstream systems can become less reliable. ASR may receive a corrupted mixture of user speech and agent echo. Turn-taking logic may falsely detect user interruption. Barge-in handling may become unstable.

EchoGuard focuses on this front-end reliability layer. It uses the known far-end reference signal, which is the audio being played by the agent, to estimate and suppress speaker echo before downstream speech systems process the microphone.

---

## Core problem

In a full-duplex voice-agent call, the system has access to two important signals:

```text
far-end reference = audio played by the AI agent through the speaker
raw microphone    = what the microphone captures
```

The microphone is not clean. It can contain:

```text
microphone = near-user speech + delayed far-end echo + noise
```

The key question is:

```text
Can we use the far-end reference to remove the agent's own speaker echo and make the downstream voice system more reliable?
```

EchoGuard answers this by estimating the acoustic delay, learning an echo-path filter, subtracting the predicted echo, and detecting barge-in from the cleaned residual signal.

---

## Core idea

EchoGuard models the microphone as a mixture of user speech, speaker echo, and noise.

```text
mic[n] = near_user[n] + echo_of_far_agent[n] + noise[n]
```

The echo is modeled as a delayed and filtered version of the far-end reference.

```text
echo[n] = far[n - delay] * acoustic_echo_path
```

EchoGuard estimates the delay and echo path, predicts the echo, and subtracts it from the microphone.

```text
clean[n] = mic[n] - estimated_echo[n]
```

The goal is not only to make the waveform look cleaner. The goal is to improve the behavior of systems placed after the front-end.

---

## System overview

```text
+-----------------------------+
| Far-end reference audio     |
| AI agent / TTS playback     |
+-----------------------------+
              |
              v
+-----------------------------+
| GCC-PHAT delay estimation   |
+-----------------------------+
              |
              v
+-----------------------------+
| Reference alignment         |
+-----------------------------+
              |
              v
+-----------------------------+
| Echo-path filter learning   |
+-----------------------------+
              |
              v
+-----------------------------+
| Estimated speaker echo      |
+-----------------------------+


+-----------------------------+
| Raw microphone input        |
| user + echo + noise         |
+-----------------------------+
              |
              v
+-----------------------------+
| Echo subtraction            |
+-----------------------------+
              |
              v
+-----------------------------+
| Residual echo suppression   |
+-----------------------------+
              |
              v
+-----------------------------+
| Echo-aware barge-in logic   |
+-----------------------------+
              |
              v
+-----------------------------+
| Clean speech + event flags  |
+-----------------------------+
```

EchoGuard currently runs as a Python package with file-based streaming simulation. The processing is organized around short audio frames, and the evaluation generates audio outputs, plots, JSON metrics, and downstream ASR comparison results.

---

## What EchoGuard does

EchoGuard performs four main functions:

```text
1. Estimate acoustic echo delay between far-end playback and microphone echo.
2. Learn a stable echo-path filter from far-end-dominant audio.
3. Suppress the estimated speaker echo from the raw microphone signal.
4. Detect true user barge-in without falsely triggering on far-end echo.
```

The front-end outputs:

```text
cleaned speech waveform
estimated echo waveform
barge-in event flags
frame-level diagnostic signals
JSON metrics
evaluation plots
ASR comparison artifacts
```

---

## SDK-style usage

EchoGuard can be installed locally as an editable Python package:

```powershell
pip install -e .
```

or with ASR evaluation dependencies:

```powershell
pip install -e ".[asr]"
```

After installation, it can be imported as a reusable front-end module:

```python
from echoguard import EchoGuardPipeline, generate_call_scene, load_config

cfg = load_config("configs/default.yaml")
scene = generate_call_scene(cfg)

pipeline = EchoGuardPipeline(cfg)
outputs = pipeline.process(scene)

clean_audio = outputs["clean"]
barge_in_flags = outputs["barge_in_flags"]
estimated_echo = outputs["estimated_echo"]
```

This is the current evaluation API. It processes a complete file-based scene and returns cleaned audio, estimated echo, barge-in flags, and diagnostic outputs.

The intended live integration pattern would place the same front-end logic inside an audio callback or streaming loop:

```python
from echoguard import EchoGuardPipeline, load_config

cfg = load_config("configs/default.yaml")
front_end = EchoGuardPipeline(cfg)

while audio_is_running:
    far_frame = far_end_reference_buffer.read_frame()
    mic_frame = microphone_stream.read_frame()

    # Future live API direction:
    # clean_frame, barge_in = front_end.process_frame(far_frame, mic_frame)
    # asr_stream.push(clean_frame)
    # if barge_in:
    #     voice_agent.interrupt_tts()
```

The repository currently implements the batch/file-based evaluation API and measures whether the processing is fast enough for real-time use.

---

## Front-end focus: echo-aware reliability, not generic denoising

A generic denoising system usually receives only one signal:

```text
noisy microphone → enhanced speech
```

EchoGuard uses the two signals available in a full-duplex voice product:

```text
raw microphone input
far-end reference audio
```

The far-end reference is important because the system knows exactly what the agent played through the speaker. EchoGuard uses that reference to estimate the echo timing and echo path, then suppresses the part of the microphone signal that matches the agent's own playback.

This makes the project focused on a specific production problem:

```text
separating true user speech from the system's own speaker echo
```

That front-end reliability problem directly affects ASR accuracy, barge-in stability, and turn-taking quality.

---

## Echo delay estimation

Before echo can be removed, the system must estimate how much later the far-end audio appears in the microphone.

EchoGuard uses GCC-PHAT for delay estimation. GCC-PHAT compares the far-end reference and microphone signal in the frequency domain and finds the time shift where the reference best matches the echo component inside the microphone.

In the main evaluation scenario:

```text
True echo delay      : 1360 samples
Estimated echo delay : 1360 samples
Delay error          : 0.0 ms
```

At 16 kHz:

```text
1360 samples / 16000 samples/sec = 85 ms
```

This shows that the front-end recovers the acoustic delay exactly in the controlled full-duplex test.

---

## Echo-path calibration

The speaker-to-microphone path is not just a delay. The room, device, speaker, microphone, and reflections all shape the echo.

EchoGuard learns an FIR echo-path filter from a far-end-dominant calibration region.

During this region:

```text
agent is speaking
user has not started speaking yet
microphone mostly contains far-end echo + noise
```

This is a safer region for estimating the echo path.

The design avoids aggressive adaptation during double-talk, where the microphone contains both echo and user speech.

```text
mic = echo + user speech + noise
```

If the echo filter adapts during double-talk, it may incorrectly treat the user's voice as part of the echo path. EchoGuard avoids that failure by learning the filter during a far-end-dominant calibration window and then applying it during the rest of the call.

---

## Echo-aware barge-in detection

Barge-in means the user starts speaking while the agent is still speaking.

A simple raw-energy detector might use this logic:

```text
if mic energy is high while agent is speaking:
    user interrupted
```

This is unstable because the microphone can be loud simply because the agent's own speech is leaking back as echo.

EchoGuard detects barge-in from the residual signal after echo suppression.

The detector checks:

```text
far-end is active
residual energy rises above the learned residual floor
residual energy is strong enough absolutely
residual is not simply echo-correlated
condition persists for multiple frames
```

This makes the detector more stable in full-duplex voice-agent conditions.

---

## Evaluation setup

EchoGuard is evaluated as a front-end layer in three ways:

```text
1. Front-end signal quality
2. Downstream barge-in reliability
3. Downstream ASR robustness
```

The evaluation uses Mini LibriSpeech utterances as clean source speech with known transcripts. EchoGuard then creates controlled full-duplex voice-agent scenarios by mixing:

```text
near-user speech
+ delayed far-end speaker echo
+ background noise
```

This provides a repeatable way to measure both signal-level improvement and downstream system behavior.

---

## Front-end signal quality

The front-end is first evaluated using signal-processing metrics.

| Metric           |       Result |
| ---------------- | -----------: |
| Estimated delay  | 1360 samples |
| True delay       | 1360 samples |
| Delay error      |       0.0 ms |
| Input SNR        |      4.13 dB |
| Output SNR       |     11.43 dB |
| SNR gain         |     +7.30 dB |
| Echo reduction   |     18.56 dB |
| Mean ERLE        |      9.48 dB |
| Real-time factor |        0.059 |

The result shows that EchoGuard correctly estimates the echo delay, suppresses speaker echo, improves near-user signal quality, and runs faster than real time in the current file-based streaming evaluation.

A real-time factor of `0.059` means:

```text
processing time / audio duration = 0.059
```

So the Python implementation runs at roughly:

```text
1 / 0.059 ≈ 17x faster than real time
```

This does not mean the project is already wired to live microphone input. It means the current implementation has enough computational headroom for real-time integration.

---

## Downstream barge-in comparison

The barge-in evaluation compares two systems:

```text
Baseline:
raw microphone energy gate

EchoGuard:
echo-aware residual detector
```

| Detector            | Barge-in detected | Latency | False barge-in frames | False barge-in rate |
| ------------------- | ----------------: | ------: | --------------------: | ------------------: |
| Raw mic energy gate |               Yes |   30 ms |                    58 |               0.411 |
| EchoGuard           |               Yes |   40 ms |                     0 |               0.000 |

The raw microphone detector is slightly faster, but it falsely triggers many times before the user actually speaks. It mistakes far-end speaker echo for user interruption.

EchoGuard adds only 10 ms of latency in this test, but eliminates false barge-in triggers.

```text
Raw mic energy gate:
false barge-in rate = 0.411

EchoGuard:
false barge-in rate = 0.000
```

This is one of the main voice-agent reliability results.

For a real product, avoiding false interruption is critical. A voice agent that stops speaking because it hears its own echo creates a broken user experience. EchoGuard prevents that failure mode.

---

## Downstream ASR comparison

EchoGuard was also evaluated as a front-end before an existing ASR model.

The same ASR model is run on two inputs for each test pair:

```text
raw microphone input
EchoGuard-cleaned output
```

The ASR experiment uses 10 Mini LibriSpeech full-duplex test pairs. For each pair, one utterance is used as the far-end agent playback and another utterance is used as the near-end user speech. EchoGuard then creates the corrupted microphone signal by adding delayed far-end echo and noise.

### 10-pair ASR batch result

| Metric     | Raw microphone | EchoGuard output |
| ---------- | -------------: | ---------------: |
| Mean WER   |          0.747 |            0.115 |
| Median WER |          1.000 |            0.125 |

Additional batch metrics:

| Metric                        |      Result |
| ----------------------------- | ----------: |
| Mean absolute WER improvement |       0.632 |
| Mean relative WER reduction   |      84.62% |
| Pairs improved                |      7 / 10 |
| Pairs same or better          |     10 / 10 |
| Mean echo delay error         | 0.0 samples |
| Mean ERLE                     |     7.73 dB |

This is the strongest downstream ASR result:

```text
Raw mic mean WER    : 0.747
EchoGuard mean WER : 0.115
Relative WER gain  : 84.62%
```

EchoGuard improved ASR on 7 out of 10 pairs and was never worse than the raw microphone input on the batch. This shows that the front-end improves downstream ASR robustness under controlled full-duplex echo and noise conditions.

### Representative ASR transcript

One representative test case:

| Signal sent to ASR | Transcript                                                            |   WER |
| ------------------ | --------------------------------------------------------------------- | ----: |
| Reference          | `graham on the other hand was ill at ease`                            |     — |
| Raw microphone     | `but you mistake the action mr bramber the other hand was ill of eat` | 1.000 |
| EchoGuard output   | `ram on the other hand was ill of eat`                                | 0.333 |

The raw microphone transcript is heavily corrupted by far-end echo and noise. After EchoGuard, the transcript moves much closer to the intended user utterance.

---

## Product impact

EchoGuard is useful for speech products where a system must listen while it is also speaking.

Examples include:

```text
voice agents
AI customer support calls
real-time speech translation
browser-based voice assistants
meeting assistants
smart speaker interfaces
call-center speech intelligence
telephony and conferencing systems
```

In these products, the front-end must handle:

```text
speaker echo
user interruption
double-talk
noisy microphone input
low-latency processing
unstable raw-energy decisions
```

EchoGuard improves this layer by converting a corrupted microphone stream into a cleaner signal and a more reliable barge-in state before downstream AI systems consume the audio.

---

## Example visualizations

The project generates plots under:

```text
outputs/
```

### Full-duplex waveform overview

This plot shows the far-end reference, raw microphone input, estimated echo, and EchoGuard output.

```text
Far       : agent playback
Mic       : user speech + far-end echo + noise
Est Echo  : echo estimated by EchoGuard
Clean     : EchoGuard output
```

![Full-duplex waveform overview](outputs/waveforms.png)

---

### Echo cancellation over time

ERLE measures echo reduction over time.

```text
ERLE = 10 log10(echo_before_power / echo_after_power)
```

Higher values indicate stronger echo suppression.

![ERLE over time](outputs/erle.png)

---

### Barge-in comparison

This plot compares the raw microphone energy detector against EchoGuard's echo-aware detector.

The baseline triggers falsely during far-end echo. EchoGuard waits until the true user interruption and avoids false barge-ins.

![Barge-in comparison](outputs/barge_in_comparison.png)

---

### Raw microphone energy failure mode

The raw microphone energy rises even before the user speaks because the microphone contains far-end speaker echo. This explains why a simple energy gate is not reliable for voice-agent interruption handling.

![Baseline energy plot](outputs/baseline_energy.png)

---

### Representative ASR input spectrogram comparison

The 10-pair ASR table reports the averaged quantitative result. The spectrogram below is one representative pair used to visualize why the front-end helps the recognizer.

```text
Raw mic input:
near-user speech mixed with far-end echo and noise

EchoGuard output:
echo-dominant regions are attenuated and near-user speech is more isolated

Near-clean reference:
target user speech source used for controlled evaluation
```

![ASR spectrogram comparison](outputs/asr_spectrogram_comparison.png)

---

## Generated outputs

The main scripts generate:

```text
outputs/far.wav
outputs/near_clean.wav
outputs/mic_input.wav
outputs/mic_network.wav
outputs/echo_true.wav
outputs/estimated_echo.wav
outputs/residual.wav
outputs/echoguard_clean.wav

outputs/metrics.json
outputs/summary.txt

outputs/waveforms.png
outputs/erle.png
outputs/barge_in.png
outputs/barge_in_comparison.png
outputs/baseline_energy.png

outputs/asr_raw_mic.wav
outputs/asr_echoguard_clean.wav
outputs/asr_reference_near.wav
outputs/asr_comparison.json
outputs/asr_spectrogram_comparison.png
outputs/asr_transcript_comparison.txt

outputs/asr_batch/asr_batch_results.csv
outputs/asr_batch/asr_batch_summary.json
outputs/asr_batch/asr_batch_manifest.json
```

---

## Project structure

```text
speechguard/
├── configs/
│   └── default.yaml
├── data/
│   ├── external/
│   ├── far_agent.wav
│   ├── near_user.wav
│   ├── near_user.txt
│   └── librispeech_pair_manifest.json
├── echoguard/
│   ├── __init__.py
│   ├── dsp.py
│   ├── io_audio.py
│   ├── metrics.py
│   ├── pipeline.py
│   ├── simulator.py
│   └── utils.py
├── outputs/
│   └── asr_batch/
├── scripts/
│   ├── evaluate_asr.py
│   ├── evaluate_asr_batch.py
│   ├── evaluate_barge_in.py
│   ├── plot_asr_spectrograms.py
│   ├── prepare_librispeech_pair.py
│   └── run_demo.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Configuration

The main configuration file is:

```text
configs/default.yaml
```

Important settings:

```text
sample_rate          : 16000
frame_ms             : 20
hop_ms               : 10
duration_sec         : 8.0
far_start_sec        : 0.7
near_start_sec       : 2.6
echo_delay_ms        : 85
echo_gain            : 0.55
noise_snr_db         : 12.0
jitter_max_ms        : 30
packet_loss_rate     : 0.03
```

The default configuration creates a full-duplex call where the agent starts speaking first, and the user interrupts while the agent is still active.

---

## How to run

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install EchoGuard locally

Install the package in editable mode:

```powershell
python -m pip install --upgrade pip
pip install -e .
```

For ASR evaluation:

```powershell
pip install -e ".[asr]"
```

You can verify the SDK-style import:

```powershell
python -c "from echoguard import EchoGuardPipeline, generate_call_scene, load_config; print('EchoGuard SDK import OK')"
```

Expected output:

```text
EchoGuard SDK import OK
```

### 3. Prepare Mini LibriSpeech utterance pair

Download and extract Mini LibriSpeech into:

```text
data/external/
```

Then run:

```powershell
python .\scripts\prepare_librispeech_pair.py
```

This creates:

```text
data/far_agent.wav
data/near_user.wav
data/near_user.txt
```

### 4. Run the main pipeline

```powershell
python .\scripts\run_demo.py
```

This generates the main audio files, metrics, waveform plot, ERLE plot, and barge-in timeline.

### 5. Run barge-in comparison

```powershell
python .\scripts\evaluate_barge_in.py
```

This compares the raw microphone energy gate against EchoGuard.

### 6. Run single-pair ASR comparison

```powershell
python .\scripts\evaluate_asr.py
```

This compares ASR on raw microphone input versus EchoGuard-cleaned output for one representative pair.

### 7. Generate ASR spectrogram plot

```powershell
python .\scripts\plot_asr_spectrograms.py
```

### 8. Run 10-pair ASR batch evaluation

```powershell
python .\scripts\evaluate_asr_batch.py
```

This saves:

```text
outputs/asr_batch/asr_batch_results.csv
outputs/asr_batch/asr_batch_summary.json
```

---

## Current results

### Front-end metrics

```text
Estimated delay samples : 1360
True delay samples      : 1360
Delay error             : 0.0 ms
Input SNR               : 4.13 dB
Output SNR              : 11.43 dB
SNR gain                : 7.30 dB
Echo reduction          : 18.56 dB
Mean ERLE               : 9.48 dB
Real-time factor        : 0.059
```

### Barge-in comparison

```text
Raw mic energy gate:
false barge-in rate = 0.411
barge-in latency    = 30 ms

EchoGuard:
false barge-in rate = 0.000
barge-in latency    = 40 ms
```

### ASR batch comparison

```text
10-pair Mini LibriSpeech full-duplex evaluation

Mean raw mic WER        : 0.747
Mean EchoGuard WER     : 0.115
Mean relative WER gain : 84.62%
Pairs improved          : 7 / 10
Pairs same or better    : 10 / 10
```

---

## Main takeaway

EchoGuard improves both signal-level quality and downstream voice-agent behavior.

```text
Signal improvement:
18.56 dB echo reduction
7.30 dB SNR gain
0.0 ms delay error
0.059 real-time factor

Voice-agent improvement:
false barge-in rate drops from 0.411 to 0.000

ASR improvement:
mean WER drops from 0.747 to 0.115 over 10 full-duplex pairs
```

The key result is that EchoGuard does not only make the audio cleaner. It makes downstream speech systems behave more reliably.

---

## Evaluation note

The ASR evaluation uses Mini LibriSpeech as clean source speech with known transcripts. EchoGuard then creates controlled full-duplex scenarios by adding delayed far-end echo and noise.

A near-clean ASR reference is also generated as a sanity check. The main downstream comparison is:

```text
ASR(raw corrupted microphone)
vs
ASR(EchoGuard output)
```

The 10-pair ASR batch result is the primary ASR metric. The spectrogram and transcript shown above are representative examples for qualitative inspection.

---

## Current limitations

* The current evaluation uses a controlled full-duplex simulation rather than a physical room recording.
* The echo path is synthetic, but includes delay, gain, multipath reflections, and noise.
* The current implementation is a Python prototype. It is structured around real-time frames, but it is not yet integrated with a live audio callback or WebRTC stream.
* The ASR batch evaluation currently uses 10 Mini LibriSpeech full-duplex pairs. A larger evaluation should include more utterance pairs and more acoustic conditions.
* The residual suppression stage is lightweight and deterministic. A production system could replace it with a stronger residual echo suppressor or learned post-filter.
* Echo-path calibration currently assumes a far-end-dominant region is available before user speech. A production version should support continuous adaptation with robust double-talk protection.

---

## Future work

Practical next steps:

```text
Evaluate ASR WER across a larger set of LibriSpeech utterance pairs
Add real recorded speaker-to-microphone full-duplex audio
Port GCC-PHAT and echo-path filtering to C++
Integrate with a live audio callback or WebRTC-style stream
Add double-talk-aware online echo-path adaptation
Add packet-loss concealment and jitter-buffer evaluation
Test with multiple ASR models and voice-agent pipelines
Expose cleaned audio and barge-in events through a lightweight API
```

---

## Project summary

EchoGuard is a real-time-capable full-duplex audio front-end for voice-agent systems. It estimates acoustic echo delay, learns an echo-path filter from far-end-dominant audio, suppresses far-end speaker echo, and detects true user barge-in from the cleaned residual signal.

The project shows measurable improvements at both the front-end and downstream system level:

```text
0.0 ms echo delay error
18.56 dB echo reduction
7.30 dB SNR gain
0.059 real-time factor
0.411 → 0.000 false barge-in rate
0.747 → 0.115 mean ASR WER over 10 full-duplex pairs
```

EchoGuard makes downstream voice-AI systems more reliable by cleaning the microphone signal before ASR or voice-agent logic sees it.
