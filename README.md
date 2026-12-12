# Mind In Bloom

**An interactive, data-driven ecosystem that visualizes the relationship between human emotions and environmental balance.**

A consumer EEG headset streams brain activity into Unity, which turns it into an emotional state on the valence-arousal model. That state changes the weather, the light and the life of a cherry-blossom grove: happiness brings sunshine and blooming trees, while negative emotion brings rain and lets the grove fade. The project explores how both positive and negative emotions contribute to well-being, and suggests that emotional health isn't about eliminating certain feelings but about finding balance between them.

<p align="center">
  <a href="docs/demo.mp4">
    <img src="docs/preview.gif" alt="Mind In Bloom demo preview" width="640">
  </a>
</p>

<img width="970" height="541" alt="image" src="https://github.com/user-attachments/assets/996f66da-e23b-4b3c-9c7b-f96d15375437" />

## What it does

The headset's brain-wave bands are reduced to two numbers, then mapped onto the scene.

| Signal | How it is computed | What it controls |
| --- | --- | --- |
| **Valence** (−1 to 1) | Frontal alpha asymmetry between the right and left hemispheres | Rain intensity, and the blossoms and bushes fading away |
| **Arousal** (−1 to 1) | Ratio of (beta + gamma) to (alpha + theta), compressed with `tanh` | Brightness of the sun and sky |

The two values place you in one of four quadrants (or Neutral near the center). The scene shows the state as text, with a short, gentle message underneath.

| Quadrant | Valence | Arousal | In the scene |
| --- | --- | --- | --- |
| Calm / Relaxed | + | − | Soft, dim light, blossoms in full bloom |
| Excited / Happy | + | + | Bright sky and sun, blossoms in full bloom |
| Angry / Tense | − | + | Bright light, heavy rain, the grove starts to fade |
| Sad / Tired | − | − | Dim light, rain, the grove fades |

The original concept also imagined heat and fire for anger. The current build shows anger through light and rain only.

A quadrant must hold for half a second before the display changes, and the lighting and rain glide between values instead of jumping.

## Concept

The environment is a metaphor for the mind.

- **Neuroplasticity and environmental fluidity.** Just as weather and landscapes keep shifting, the brain keeps forming, strengthening and weakening connections based on experience.
- **Making internal states visible.** EEG gives a way to explore emotional and mental changes that are otherwise invisible.
- **Weather as emotion.** Rainfall, light and natural elements show that emotions fluctuate rather than stay fixed.
- **Care and balance.** An ecosystem needs tending to thrive, and so does a brain: positive experiences, stress management and emotional regulation all help.
- **Mindfulness and self-awareness.** Noticing an emotional state is the first step toward caring for it. The on-screen text pairs each state with a short, gentle message for that reason.

## Research background

The project is built on the following ideas (from the accompanying seminar, *Dig Deep in Your Mind*).

- **Circumplex model of affect.** Emotion is placed on two axes, valence (negative to positive) and arousal (low to high), giving four quadrants (Russell, 1980). Mind In Bloom uses this continuous model rather than discrete emotion labels.
- **Frontal alpha asymmetry (FAA).** The difference in alpha power between the right and left frontal brain is a common marker of positive versus negative emotion. Alpha power is inversely related to activation, so relatively more left-frontal activation is linked to positive emotion (Davidson, 1992; Coan & Allen, 2004).
- **Frequency bands.** Theta, alpha, beta and gamma power are used as inputs. Studies such as DEAP link arousal and valence to band power at different scalp locations (Koelstra et al., 2012).
- **Positivity ratio.** Fredrickson's proposed 3:1 ratio of positive to negative emotion is associated with "flourishing". It doesn't call for zero negative emotion, which fits the project's theme of balance (Fredrickson & Losada, 2005).
- **Emotion and the brain.** Prolonged stress is linked to weakened synaptic connections and effects on the hippocampus and prefrontal cortex, while positive experiences support plasticity, learning and memory (including through BDNF).

### Limits

Mind In Bloom is an artwork, not a diagnostic tool. The valence and arousal values are rough estimates.

- Brain-emotion links are weak and differ between people (Koelstra et al., 2012).
- Emotion-recognition models perform near chance on new people, so each person needs calibration (Pandilova et al., 2026). This project does not yet include a calibration step.
- Valence here comes from alpha power summed over the whole left and right hemispheres (7 channels each), not only from the frontal electrodes F3 and F4, so it is a simplified version of classic FAA.
- Results are estimates, not definitive readouts of how someone feels.

## How it works

```
EEG headset ──► main.py ──► tools/band-OSC.py ──OSC (UDP 6969)──► Unity
                                                                    │
                          EEGReceiver  →  Converter  →  EmotionDetector
                                                          │
                        LightController · RainController · EnvironmentController
```

| Script | Role |
| --- | --- |
| `EEGReceiver` | Listens for OSC messages `/alpha`, `/beta`, `/theta`, `/gamma` (14 floats each) on port 6969 |
| `Converter` | Computes valence (FAA) and arousal from the band values |
| `EmotionDetector` | Classifies the quadrant, with a dead zone and a hold time, and updates the on-screen text |
| `LightController` | Maps arousal to sun intensity and skybox exposure |
| `RainController` | Maps valence to the rain particle emission rate |
| `EnvironmentController` | Fades leaf and bush materials and the petal particles as negative emotion rises |
| `EEGLauncher` | Optionally starts the two Python scripts when the scene plays |

**Channel order** (the same in Python and Unity): `AF3, F7, F3, FC5, T7, P7, O1 | O2, P8, T8, FC6, F4, F8, AF4`. The first 7 channels are treated as the left hemisphere and the last 7 as the right.

## Requirements

- Unity 6 with the Universal Render Pipeline (the project uses URP assets and `FindAnyObjectByType`)
- [OSC Jack](https://github.com/keijiro/OscJack) (`jp.keijiro.osc-jack`) installed through the Package Manager
- TextMeshPro
- Python 3 with `python-osc` (`pip install python-osc`)
- A 14-channel EEG headset with the channel layout above (an Emotiv EPOC-style headset), or the built-in simulator (see below)

The Python scripts `main.py` and `tools/band-OSC.py` come from the separate `IMD-Lab-EEG` folder and are **not** included in the Unity package.

## Setup

1. Create a new Unity 6 project with the URP template.
2. Install OSC Jack from the Package Manager (**Add package from git URL**, or from your registry).
3. Import the package: **Assets > Import Package > Custom Package**, then choose `MindInBloom.unitypackage`.
4. Open `Assets/Mind_In_Bloom/Scenes/MindInBloom.unity`.
5. Check the scene wiring:
   - The object that holds `EEGReceiver` must be named exactly **`EEGReceiver`**, because `Converter` finds it with `GameObject.Find("EEGReceiver")`.
   - `EmotionDetector` needs its **Converter** field assigned, plus the two TMP text fields.
   - `LightController` needs the **Sun** light and the **Skybox Material**.
   - `RainController` needs the rain **Particle System**.
   - `EnvironmentController` needs the leaf and bush materials, and optionally the petal particle system.

### Running with a headset

1. Charge the headset and turn it on. Most headsets of this type cannot operate while charging.
2. Connect it to your computer (USB receiver or Bluetooth) and check contact quality in the headset's own software.
3. Either:
   - **Use the launcher:** select the `EEGLauncher` component and set `pythonPath` and `repoFolder` to match your machine (the defaults point to the original author's folders), or
   - **Run the scripts yourself** in two terminals, from the `IMD-Lab-EEG` folder: `python main.py`, then `python tools/band-OSC.py`. Turn off `EEGLauncher` in this case so it doesn't start duplicates, and you'll see any errors.
4. Press **Play** in Unity.

### Running without a headset (demo mode)

```
pip install python-osc
python tools/simulate_eeg.py
```

This sends fake band data to port 6969 and loops through all four quadrants (calm → happy → angry → sad), holding each for about 6 seconds. It is the quickest way to try the scene or show it off. Don't run it at the same time as the real scripts, since both send to the same port.

## Troubleshooting

| Problem | Likely cause and fix |
| --- | --- |
| `SocketException: Only one usage of each socket address...` | Something already holds UDP port 6969, often an orphaned socket in the Unity editor after a script recompile in Play mode, or a stray Python process. Find it with `netstat -ano -p UDP \| findstr :6969` and `tasklist /fi "PID eq <pid>"`. Close that process (restart Unity if it's `Unity.exe`). |
| Everything reads 0 | Unity is not receiving data. Press Play and watch the **Alpha** array on `EEGReceiver`. If it stays at 0, test with `tools/simulate_eeg.py`: if that works, the problem is the headset or the Python scripts. |
| Python never starts from Unity | The paths in `EEGLauncher` are specific to one machine. Update them, or set `CreateNoWindow = false` to see the output. |
| `NullReferenceException` in `Converter` | No object named `EEGReceiver` was found in the scene. |

## Project layout

```
Assets/Mind_In_Bloom/
├── Code/
│   ├── Technical/     EEGReceiver, Converter, EmotionDetector, EEGLauncher
│   └── Environment/   LightController, RainController, EnvironmentController
├── Materials/         Grass, water, foliage shaders (Shader Graph), skyboxes
├── Prefabs/           Trees and foliage
├── Scenes/            MindInBloom.unity
├── Texture/           Water droplet, leaf and water maps
└── ...                Fonts (Lora, Passions Conflict) and the tree pack
```

## References

- Koelstra, S. et al. (2012). DEAP: A database for emotion analysis using physiological signals. *IEEE Transactions on Affective Computing*, 3(1), 18-31.
- Pandilova, E. et al. (2026). Subject identity confounds qEEG emotion recognition on DEAP and DREAMER. *Sensors*, 26(17), 5327.
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6), 1161-1178.
- Davidson, R. J. (1992). Anterior cerebral asymmetry and the nature of emotion. *Brain and Cognition*, 20(1), 125-151.
- Coan, J. A., & Allen, J. J. B. (2004). Frontal EEG asymmetry as a moderator and mediator of emotion. *Biological Psychology*, 67(1-2), 7-49.
- Fredrickson, B. L., & Losada, M. F. (2005). Positive affect and the complex dynamics of human flourishing. *American Psychologist*, 60(7), 678-686.

## Credits

- Fonts: Lora and Passions Conflict (SIL Open Font License, included with the fonts)
- Tree models: *gravel rally tree pack* (27 trees, 3 seasons)
- Skybox HDRIs: Fluffball Day and Skyhigh Fluffy Cloud Field
- Water droplet texture from Pngtree
- OSC library: [OSC Jack](https://github.com/keijiro/OscJack) by Keijiro Takahashi

> **To do:** confirm the license terms of the tree pack, the HDRIs and the Pngtree texture before publishing, and add the project authors here (Selina Li, plus any collaborators) and the course (IMDM 327).
