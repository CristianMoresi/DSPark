// DSParkLab - Presets
// Settings to start listening from, for the effects with many controls.
//
// A preset is the slot at its defaults with a few controls set: choosing one
// in the header of the effect (or stepping with [ and ]) leaves the effect in
// a state worth hearing, and its note says what it shows and what to compare.
// Controls are named as the interface names them; a name a slot does not have
// is left out and listed in red next to the preset box.
//
// Choice controls take the index of the option (0 is the first).

#pragma once

#include "EffectSlot.h"

#include <cstring>
#include <vector>

namespace dsplab {

/// The slot with this name, or nullptr.
inline EffectSlot* findSlot(std::vector<EffectSlot>& all, const char* name)
{
    for (auto& slot : all)
        if (slot.name == name) return &slot;
    return nullptr;
}

/// The Volume the Synthesizer slot starts at, in dB. The synthesizer's own
/// default leaves room for one voice; the slot plays a chord by itself, so
/// its default is the level that chord needs (the level of "Init saw").
inline constexpr float kSynthesizerSlotVolumeDb = -13.5f;

/// Adds the presets of the Synthesizer slot.
///
/// A preset names its controls as the interface does: those of the Play tab
/// ("Pattern", "Root Note", "Chord", "Tempo", "Note Length", "Velocity",
/// "Input Mix", "Output Limiter") and those of the synthesizer by the display
/// names of its parameter table ("Osc 1 Wave", "Cutoff", "Env 1 Attack", ...).
/// A choice takes the index of its option, a switch 0 or 1, a knob its value
/// in the unit shown. Every control a preset does not name is at its default,
/// the Play tab's included.
///
/// Level. Every preset carries its own Volume, set from a measurement of what
/// the slot renders with it (CheckSynthesizerPresets.cpp, which the build
/// checks run): the highest sample at -6 dBFS, or lower where the loudest
/// second would otherwise pass -16 dBFS RMS. A preset added or changed is
/// measured again and its Volume moved by what the check reports.
///
/// Order: the sound with every control at its default, the sounds a
/// synthesizer is judged by (basses, leads, pads, keys, drums, effects), the
/// settings that push it to its limits, and one preset for each part.
inline void addSynthesizerPresets(EffectSlot& s)
{
    s.addPreset("Init saw", "Every control at its default: one saw through the open filter, as a held chord.", {});

    // --- Basses ---------------------------------------------------------------------
    s.addPreset("Bass: sub", "A sine with a second one an octave under it: only the fundamentals. Each note must start and end with no click.",
        { { "Volume", -7.9f }, { "Pattern", 2 }, { "Root Note", 36 }, { "Tempo", 100 }, { "Note Length", 0.6f }, { "Voice Mode", 1 },
          { "Osc 1 Wave", 0 }, { "Sub Level", 0.5f }, { "Sub Wave", 2 }, { "Filter Type", 0 }, { "Env 1 Attack", 5 },
          { "Env 1 Release", 90 } });
    s.addPreset("Bass: ladder", "A saw over a square sub through the ladder low-pass, which its envelope closes on every note. Move Cutoff, Resonance, Env Amount and Drive: the sound a subtractive synthesizer is judged by.",
        { { "Volume", -2.8f }, { "Pattern", 1 }, { "Root Note", 36 }, { "Chord", 2 }, { "Tempo", 110 }, { "Note Length", 0.6f },
          { "Voice Mode", 1 }, { "Sub Level", 0.6f }, { "Cutoff", 220 }, { "Resonance", 0.35f }, { "Env Amount", 3.5f },
          { "Env 2 Decay", 220 }, { "Env 2 Sustain", 0.1f }, { "Drive", 2 }, { "Env 1 Release", 60 },
          { "Ladder Self Oscillation", 0 } });
    s.addPreset("Bass: two saws", "Two saws a quarter of a semitone apart, beating slowly under a low-pass, over a sine sub. The beating must be even, with no steps in it.",
        { { "Volume", -6.4f }, { "Pattern", 2 }, { "Root Note", 33 }, { "Tempo", 70 }, { "Note Length", 0.95f }, { "Voice Mode", 1 },
          { "Osc 2 Level", 1 }, { "Osc 1 Fine", -14 }, { "Osc 2 Fine", 14 }, { "Oscillator Phase", 1 }, { "Cutoff", 450 },
          { "Resonance", 0.15f }, { "Sub Level", 0.4f }, { "Sub Wave", 2 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Bass: FM", "Two operators: the modulator falls fast, so each note starts bright and settles round. Op 2 Level is the brightness, Op 2 Ratio the color.",
        { { "Volume", 2 }, { "Engine", 1 }, { "FM Algorithm", 4 }, { "Op 2 Level", 0.3f }, { "Op 2 Decay", 160 },
          { "Op 2 Sustain", 0.1f }, { "Op 1 Decay", 700 }, { "Op 1 Sustain", 0.5f }, { "Filter Type", 0 }, { "Pattern", 1 },
          { "Root Note", 36 }, { "Chord", 3 }, { "Tempo", 110 }, { "Note Length", 0.5f }, { "Voice Mode", 1 } });
    s.addPreset("Bass: pulse width", "A pulse whose width LFO 1 moves between 15 and 85 percent. The tone thins and fills with no click as the width nears each end.",
        { { "Volume", -5 }, { "Osc 1 Wave", 3 }, { "LFO 1 Rate", 0.7f }, { "LFO 1 Mode", 0 }, { "Mod 1 Source", 9 },
          { "Mod 1 Destination", 11 }, { "Mod 1 Amount", 0.35f }, { "Cutoff", 900 }, { "Resonance", 0.2f }, { "Env Amount", 2 },
          { "Env 2 Decay", 300 }, { "Pattern", 1 }, { "Root Note", 36 }, { "Chord", 2 }, { "Tempo", 100 }, { "Voice Mode", 1 },
          { "Note Length", 0.7f }, { "Ladder Self Oscillation", 0 } });

    // --- Leads ----------------------------------------------------------------------
    s.addPreset("Lead: saw with glide", "One legato voice sliding from note to note, two saws a little apart, a vibrato that fades in. The slide must be smooth and the notes must join with no click.",
        { { "Volume", -4.4f }, { "Pattern", 1 }, { "Root Note", 60 }, { "Tempo", 100 }, { "Note Length", 1 }, { "Voice Mode", 2 },
          { "Glide", 70 }, { "Osc 2 Level", 0.8f }, { "Osc 2 Fine", 8 }, { "Cutoff", 3200 }, { "Resonance", 0.2f },
          { "LFO 1 Rate", 5.5f }, { "LFO 1 Delay", 200 }, { "LFO 1 Fade In", 400 }, { "Mod 1 Source", 9 },
          { "Mod 1 Destination", 1 }, { "Mod 1 Amount", 0.2f }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Lead: hard sync", "Oscillator 1 restarts with every period of the note while envelope 2 sweeps its own pitch down from two and a half octaves above: the tearing sweep of a synced oscillator. A tone that moves against the sweep would be aliasing.",
        { { "Volume", -6.1f }, { "Osc 1 Sync", 1 }, { "Mod 1 Source", 12 }, { "Mod 1 Destination", 2 }, { "Mod 1 Amount", 30 },
          { "Env 2 Attack", 5 }, { "Env 2 Decay", 1200 }, { "Env 2 Sustain", 0.15f }, { "Filter Type", 0 }, { "Pattern", 2 },
          { "Root Note", 45 }, { "Tempo", 60 }, { "Note Length", 0.9f } });
    s.addPreset("Lead: square", "A square wave, hollow like a reed, one voice with a short glide and a late vibrato.",
        { { "Volume", -8 }, { "Osc 1 Wave", 3 }, { "Cutoff", 2600 }, { "Resonance", 0.1f }, { "LFO 1 Rate", 5 },
          { "LFO 1 Delay", 250 }, { "LFO 1 Fade In", 300 }, { "Mod 1 Source", 9 }, { "Mod 1 Destination", 1 },
          { "Mod 1 Amount", 0.15f }, { "Pattern", 1 }, { "Root Note", 60 }, { "Chord", 1 }, { "Tempo", 110 }, { "Voice Mode", 1 },
          { "Glide", 25 }, { "Note Length", 0.8f }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Lead: seven saws", "Seven detuned saws to a note, spread across the stereo field, as a chord: 28 saws. It must sound wide and even. Set Oscillator Phase to Reset to hear the copies start together instead.",
        { { "Volume", -16 }, { "Unison", 7 }, { "Unison Detune", 35 }, { "Unison Spread", 0.9f }, { "Oscillator Phase", 1 },
          { "Filter Type", 5 }, { "Cutoff", 7000 }, { "Resonance", 0.1f }, { "Env 1 Release", 500 }, { "Note Length", 0.9f } });

    // --- Pads -----------------------------------------------------------------------
    s.addPreset("Pad: soft", "Two saws a few cents apart, three in unison with independent starting phases, through a low-pass, with a slow attack and a long release.",
        { { "Volume", -12.6f }, { "Osc 1 Wave", 2 }, { "Osc 2 Level", 0.7f }, { "Osc 2 Fine", 9 }, { "Cutoff", 1400 },
          { "Resonance", 0.15f }, { "Env 1 Attack", 600 }, { "Env 1 Release", 1800 }, { "Unison", 3 }, { "Unison Detune", 14 },
          { "Oscillator Phase", 1 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Pad: strings", "Three saws, two voices of each, drifting like an ensemble, with a high-pass after the ladder (Filter 2) to clear the bottom. Slow attack, long release.",
        { { "Volume", -16.1f }, { "Osc 2 Level", 0.9f }, { "Osc 2 Fine", 11 }, { "Osc 3 Level", 0.6f }, { "Osc 3 Octave", 1 },
          { "Osc 3 Fine", -7 }, { "Unison", 2 }, { "Unison Detune", 16 }, { "Oscillator Phase", 1 }, { "Analog Drift", 0.3f },
          { "Cutoff", 2400 }, { "Resonance", 0.1f }, { "Filter 2 Type", 2 }, { "Filter 2 Cutoff", 160 }, { "Env 1 Attack", 350 },
          { "Env 1 Release", 1200 }, { "Chord", 1 }, { "Note Length", 0.9f }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Pad: wavetable motion", "Two wavetables, harmonic and formant, whose position LFO 3 walks from end to end every twelve seconds. The tone must change with no step from one frame to the next.",
        { { "Volume", -15.8f }, { "Engine", 2 }, { "WT 1 Bank", 1 }, { "WT 1 Position", 0.5f }, { "WT 2 Bank", 2 }, { "WT 2 Level", 0.7f },
          { "WT 2 Position", 0.5f }, { "WT 2 Fine", 9 }, { "LFO 3 Rate", 0.08f }, { "LFO 3 Shape", 1 }, { "LFO 3 Mode", 0 },
          { "Mod 1 Source", 15 }, { "Mod 1 Destination", 12 }, { "Mod 1 Amount", 0.5f }, { "Cutoff", 6000 }, { "Env 1 Attack", 800 },
          { "Env 1 Release", 2000 }, { "Oscillator Phase", 1 }, { "Chord", 1 }, { "Note Length", 0.95f } });
    s.addPreset("Pad: choir", "Saws and a breath of noise through the formant filter, the vowel drifting between A and I. Compare with Vowels, where one note walks all five.",
        { { "Volume", -17.5f }, { "Osc 2 Level", 0.7f }, { "Osc 2 Fine", 10 }, { "Noise Level", 0.04f }, { "Filter Type", 14 },
          { "Cutoff", 1000 }, { "Resonance", 0.5f }, { "Filter Morph", 0.3f }, { "LFO 3 Rate", 0.07f }, { "LFO 3 Mode", 0 },
          { "Mod 1 Source", 15 }, { "Mod 1 Destination", 33 }, { "Mod 1 Amount", 0.3f }, { "Unison", 2 }, { "Oscillator Phase", 1 },
          { "Env 1 Attack", 500 }, { "Env 1 Release", 1500 }, { "Chord", 1 }, { "Note Length", 0.95f } });
    s.addPreset("Pad: glass", "Three pairs of operators an octave apart, each opening slowly: a bright pad whose partials arrive one after another.",
        { { "Volume", -8.9f }, { "Engine", 3 }, { "FM 6 Algorithm", 4 }, { "Op 1 Attack", 600 }, { "Op 1 Release", 2500 },
          { "Op 2 Level", 0.15f }, { "Op 2 Ratio", 2 }, { "Op 2 Attack", 900 }, { "Op 3 Level", 0.7f }, { "Op 3 Ratio", 2 },
          { "Op 3 Detune", 5 }, { "Op 3 Attack", 800 }, { "Op 3 Release", 2500 }, { "Op 4 Level", 0.12f }, { "Op 4 Ratio", 5 },
          { "Op 4 Attack", 1200 }, { "Op 5 Level", 0.4f }, { "Op 5 Ratio", 4 }, { "Op 5 Detune", -6 }, { "Op 5 Attack", 1000 },
          { "Op 5 Release", 2500 }, { "Op 6 Level", 0.08f }, { "Op 6 Ratio", 9 }, { "Op 6 Attack", 1500 }, { "Env 1 Attack", 400 },
          { "Env 1 Release", 2500 }, { "Filter Type", 0 }, { "Chord", 1 }, { "Root Note", 60 }, { "Note Length", 0.95f } });

    // --- Keys and plucks ------------------------------------------------------------
    s.addPreset("Keys: analog pluck", "A saw and a pulse an octave up, the filter snapping shut in a sixth of a second on every note of the arpeggio.",
        { { "Volume", 0.7f }, { "Osc 2 Level", 0.7f }, { "Osc 2 Wave", 3 }, { "Osc 2 Octave", 1 }, { "Cutoff", 350 },
          { "Resonance", 0.25f }, { "Env Amount", 4.5f }, { "Env 2 Decay", 170 }, { "Env 2 Sustain", 0 }, { "Env 1 Decay", 600 },
          { "Env 1 Sustain", 0 }, { "Key Track", 0.5f }, { "Pattern", 1 }, { "Root Note", 60 }, { "Tempo", 130 },
          { "Note Length", 0.5f }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Keys: funk pulse", "A narrow pulse through the ladder's band-pass, short and nasal, like a struck string keyboard.",
        { { "Volume", -2.2f }, { "Osc 1 Wave", 3 }, { "Osc 1 Pulse Width", 0.15f }, { "Filter Type", 3 }, { "Cutoff", 1100 },
          { "Resonance", 0.3f }, { "Env Amount", 2 }, { "Env 2 Decay", 120 }, { "Env 1 Decay", 350 }, { "Env 1 Sustain", 0 },
          { "Env 1 Release", 80 }, { "Pattern", 1 }, { "Tempo", 110 }, { "Note Length", 0.4f }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Keys: FM electric piano", "Three pairs of operators (algorithm 5): a body, a bell struck by a short modulator, and a soft upper pair.",
        { { "Volume", 1.9f }, { "Engine", 3 }, { "FM 6 Algorithm", 4 }, { "Op 1 Level", 1 }, { "Op 2 Level", 0.25f }, { "Op 2 Decay", 900 },
          { "Op 2 Sustain", 0.2f }, { "Op 3 Level", 0.5f }, { "Op 4 Level", 0.35f }, { "Op 4 Ratio", 14 }, { "Op 4 Decay", 120 },
          { "Op 4 Sustain", 0 }, { "Op 5 Level", 0.3f }, { "Op 6 Level", 0.15f }, { "Op 6 Ratio", 2 }, { "Op 1 Decay", 2500 },
          { "Op 1 Sustain", 0.3f }, { "Op 3 Decay", 2500 }, { "Op 3 Sustain", 0.2f }, { "Filter Type", 0 }, { "Pattern", 1 },
          { "Root Note", 48 } });
    s.addPreset("Keys: FM bell", "Four operators as two pairs, the modulators at ratios 3.5 and 7, which no harmonic series has: the partials of a bell. Each note rings three seconds. Its alias against a render at 768 kHz is below measurement at 1x (it was 53 dB down before the FM engines ran at a rate of their own).",
        { { "Volume", -4.9f }, { "Engine", 1 }, { "FM Algorithm", 4 }, { "Op 1 Decay", 3000 }, { "Op 1 Sustain", 0 }, { "Op 1 Release", 2500 },
          { "Op 2 Ratio", 3.5f }, { "Op 2 Level", 0.3f }, { "Op 2 Decay", 1800 }, { "Op 2 Sustain", 0 }, { "Op 3 Level", 0.5f },
          { "Op 3 Detune", 6 }, { "Op 3 Decay", 2500 }, { "Op 3 Sustain", 0 }, { "Op 3 Release", 2000 }, { "Op 4 Ratio", 7 },
          { "Op 4 Level", 0.25f }, { "Op 4 Decay", 500 }, { "Op 4 Sustain", 0 }, { "Env 1 Release", 3000 }, { "Filter Type", 0 },
          { "Pattern", 1 }, { "Root Note", 72 }, { "Chord", 1 }, { "Tempo", 80 }, { "Note Length", 0.9f } });
    s.addPreset("Keys: additive organ", "Sixteen partials summed one by one: Additive Tilt is their slope, Additive Odd Even hollows the tone, Additive Stretch pulls them apart like a stiff string.",
        { { "Volume", -11.8f }, { "Engine", 6 }, { "Filter Type", 0 }, { "Additive Partials", 16 }, { "Additive Tilt", 0.8f },
          { "Additive Odd Even", 0.6f } });
    s.addPreset("Pluck: string", "The string engine: String Damping darkens it as it rings, String Pick Position hollows it, String Decay is how long the fundamental lasts.",
        { { "Volume", -4.4f }, { "Engine", 4 }, { "Filter Type", 0 }, { "String Damping", 0.35f }, { "String Decay", 4000 }, { "Pattern", 1 },
          { "Root Note", 45 }, { "Env 1 Release", 1500 } });
    s.addPreset("Mallet: wooden bar", "The modal engine as a short wooden bar: a knock and a tuned ring. Move Modal Strike Position: the tone hollows as the stroke nears the middle.",
        { { "Volume", 3.3f }, { "Engine", 5 }, { "Modal Material", 1 }, { "Modal Decay", 500 }, { "Modal Brightness", 0.25f },
          { "Modal Strike Position", 0.3f }, { "Filter Type", 0 }, { "Env 1 Release", 800 }, { "Pattern", 1 }, { "Root Note", 60 },
          { "Chord", 1 }, { "Tempo", 140 }, { "Note Length", 0.5f } });
    s.addPreset("Mallet: metal bar", "The modal engine as a bar: Modal Material changes the ratios of its modes (String, Bar, Membrane, Bell), Modal Brightness how long the high ones last.",
        { { "Volume", 2 }, { "Engine", 5 }, { "Filter Type", 0 }, { "Modal Material", 1 }, { "Modal Decay", 2500 }, { "Modal Brightness", 0.6f },
          { "Pattern", 1 }, { "Root Note", 60 }, { "Env 1 Release", 2000 } });
    s.addPreset("Bell", "The modal engine's bell, struck near the rim, each note left to ring.",
        { { "Volume", 1.2f }, { "Engine", 5 }, { "Filter Type", 0 }, { "Modal Material", 3 }, { "Modal Decay", 6000 }, { "Modal Brightness", 0.7f },
          { "Modal Strike Position", 0.1f }, { "Pattern", 2 }, { "Root Note", 60 }, { "Env 1 Release", 6000 } });

    // --- Drums and effects ----------------------------------------------------------
    s.addPreset("Drum: kick", "A sine that starts four octaves up and falls in 60 ms: Pitch Env Amount and Pitch Env Decay.",
        { { "Volume", -1.2f }, { "Osc 1 Wave", 0 }, { "Filter Type", 0 }, { "Pitch Env Amount", 48 }, { "Pitch Env Decay", 60 },
          { "Env 1 Decay", 400 }, { "Env 1 Sustain", 0 }, { "Pattern", 2 }, { "Root Note", 36 }, { "Note Length", 0.5f } });
    s.addPreset("Drum: snare", "Noise over a triangle that drops an octave in 40 ms, through a high-pass: a drum made of the sources every engine has.",
        { { "Volume", -2.7f }, { "Osc 1 Wave", 1 }, { "Osc 1 Level", 0.5f }, { "Noise Level", 0.8f }, { "Pitch Env Amount", 12 },
          { "Pitch Env Decay", 40 }, { "Filter Type", 6 }, { "Cutoff", 180 }, { "Env 1 Decay", 180 }, { "Env 1 Sustain", 0 },
          { "Env 1 Release", 120 }, { "Pattern", 2 }, { "Root Note", 50 }, { "Note Length", 0.3f } });
    s.addPreset("Drum: hi-hat", "White noise alone above 7 kHz, in bursts of 60 ms.",
        { { "Volume", -6.5f }, { "Osc 1 Level", 0 }, { "Noise Level", 1 }, { "Filter Type", 6 }, { "Cutoff", 7000 }, { "Resonance", 0.2f },
          { "Env 1 Decay", 60 }, { "Env 1 Sustain", 0 }, { "Env 1 Release", 40 }, { "Pattern", 1 }, { "Tempo", 140 },
          { "Note Length", 0.2f } });
    s.addPreset("FX: sample and hold", "A random value every sixteenth note moves the cutoff of a held chord. Each step must land with no click.",
        { { "Volume", -9.3f }, { "Osc 1 Wave", 3 }, { "Cutoff", 700 }, { "Resonance", 0.6f }, { "LFO 1 Shape", 5 },
          { "LFO 1 Tempo Sync", 1 }, { "LFO 1 Division", 14 }, { "LFO 1 Mode", 0 }, { "Mod 1 Source", 9 }, { "Mod 1 Destination", 20 },
          { "Mod 1 Amount", 2.5f }, { "Chord", 2 }, { "Note Length", 1 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("FX: noise sweep", "Noise through a resonant band-pass that envelope 2 raises six octaves in seven seconds: a riser. The sweep must be smooth all the way.",
        { { "Volume", -14.2f }, { "Osc 1 Level", 0 }, { "Noise Level", 1 }, { "Filter Type", 3 }, { "Cutoff", 150 }, { "Resonance", 0.75f },
          { "Env Amount", 6.5f }, { "Env 2 Attack", 7000 }, { "Env 2 Sustain", 1 }, { "Env 1 Attack", 2000 }, { "Env 1 Release", 600 },
          { "Chord", 3 }, { "Tempo", 60 }, { "Note Length", 0.9f }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("FX: the filter sings", "Noise starts the ladder oscillating at the cutoff. Key Track at 1 tunes the whistle to the arpeggio. Turn Ladder Self Oscillation off to hear how the ring follows the noise.",
        { { "Volume", -8.4f }, { "Osc 1 Level", 0 }, { "Noise Level", 1 }, { "Resonance", 1 }, { "Ladder Self Oscillation", 1 },
          { "Key Track", 1 }, { "Cutoff", 261.6f },
          { "Env 1 Attack", 10 }, { "Env 1 Release", 250 }, { "Pattern", 1 }, { "Root Note", 60 }, { "Chord", 1 }, { "Tempo", 100 },
          { "Note Length", 0.8f }, { "Velocity", 1 } });
    s.addPreset("FX: the ladder oscillates", "The same arpeggio with a hundred times less noise. Above resonance 0.91 the ladder sustains the whistle at a level set by its saturation. Turn Ladder Self Oscillation off to hear it fall back to the level of the noise.",
        { { "Volume", -6.8f }, { "Osc 1 Level", 0 }, { "Noise Level", 0.01f }, { "Resonance", 1 }, { "Ladder Self Oscillation", 1 },
          { "Key Track", 1 }, { "Cutoff", 261.6f }, { "Env 1 Attack", 10 }, { "Env 1 Release", 250 }, { "Pattern", 1 },
          { "Root Note", 60 }, { "Chord", 1 }, { "Tempo", 100 }, { "Note Length", 0.8f }, { "Velocity", 1 } });

    // --- To its limits --------------------------------------------------------------
    s.addPreset("Stress: 16 voices of 8 saws", "Every voice the slot has: 16 notes ringing, each 8 detuned copies of 3 saws through its own ladder, 384 oscillators. The status line must reach Voices 16 and the sound must not break up.",
        { { "Volume", -22.2f }, { "Unison", 8 }, { "Unison Detune", 40 }, { "Unison Spread", 1 }, { "Oscillator Phase", 1 },
          { "Osc 2 Level", 1 }, { "Osc 2 Octave", 1 }, { "Osc 3 Level", 1 }, { "Osc 3 Octave", -1 }, { "Env 1 Release", 5000 },
          { "Cutoff", 9000 }, { "Pattern", 1 }, { "Tempo", 200 }, { "Note Length", 0.5f } });
    s.addPreset("Stress: top octaves", "A saw and a narrow pulse up to 4186 Hz with no filter. Every tone must belong to the note: one below it, or one that moves when the note does not, would be aliasing.",
        { { "Volume", -6.2f }, { "Root Note", 84 }, { "Chord", 3 }, { "Pattern", 1 }, { "Tempo", 90 }, { "Filter Type", 0 },
          { "Osc 2 Level", 1 }, { "Osc 2 Wave", 3 }, { "Osc 2 Pulse Width", 0.2f }, { "Note Length", 0.8f } });
    s.addPreset("Stress: bottom octave", "32.7 Hz with a sine two octaves under it, at 8 Hz, below hearing (a square there would be a train of clicks). Notes must start and end clean and the level must hold steady.",
        { { "Volume", -9 }, { "Root Note", 24 }, { "Pattern", 2 }, { "Tempo", 80 }, { "Note Length", 0.6f }, { "Sub Level", 1 },
          { "Sub Octave", 1 }, { "Sub Wave", 2 }, { "Cutoff", 400 }, { "Voice Mode", 1 } });
    s.addPreset("Stress: FM at full depth", "Six operators at full level and full feedback, high on the keyboard, at FM Rate High: a harsh, noisy tone by design, the same at every Oversampling setting. Its sidebands reach some 12 MHz; at High (6.14 MHz) what folds back on C5 is 24 dB under the note against a render at 98.3 MHz, at Standard (192 kHz) 7 dB. Switch FM Rate to compare.",
        { { "Volume", -2.6f }, { "Engine", 3 }, { "FM 6 Algorithm", 0 }, { "Op 2 Level", 1 }, { "Op 2 Ratio", 3 }, { "Op 3 Level", 1 },
          { "Op 3 Ratio", 2 }, { "Op 4 Level", 1 }, { "Op 4 Ratio", 5 }, { "Op 5 Level", 1 }, { "Op 5 Ratio", 7 }, { "Op 6 Level", 1 },
          { "Op 6 Ratio", 11 }, { "FM Feedback", 1 }, { "FM Rate", 1 }, { "Filter Type", 0 }, { "Pattern", 1 }, { "Root Note", 72 },
          { "Tempo", 100 } });
    s.addPreset("Stress: resonance and drive", "The ladder at Resonance 1 and Drive 10 after the saturator at full, then a second low-pass at Resonance 0.7 that rings at 2400 Hz. It must scream and stay bounded. Step Filter Type through every model: none may blow up.",
        { { "Volume", 2.7f }, { "Resonance", 1 }, { "Drive", 10 }, { "Cutoff", 600 }, { "Env Amount", 5 }, { "Env 2 Decay", 500 },
          { "Filter Saturation", 1 }, { "Filter 2 Type", 1 }, { "Filter 2 Cutoff", 2400 }, { "Filter 2 Resonance", 0.7f },
          { "Pattern", 1 }, { "Root Note", 36 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Stress: modulation at 100 Hz", "The cutoff moved two octaves at 100 Hz, the pitch a semitone at 73 Hz and the pan from side to side at 37 Hz by a square. It must sound rough but continuous: side tones, never a buzz of steps.",
        { { "Volume", -9.9f }, { "LFO 1 Rate", 100 }, { "LFO 1 Mode", 0 }, { "Mod 1 Source", 9 }, { "Mod 1 Destination", 20 },
          { "Mod 1 Amount", 2 }, { "LFO 2 Rate", 73 }, { "LFO 2 Shape", 1 }, { "LFO 2 Mode", 0 }, { "Mod 2 Source", 10 },
          { "Mod 2 Destination", 1 }, { "Mod 2 Amount", 1 }, { "LFO 3 Rate", 37 }, { "LFO 3 Shape", 4 }, { "LFO 3 Mode", 0 },
          { "Mod 3 Source", 15 }, { "Mod 3 Destination", 23 }, { "Mod 3 Amount", 1 }, { "Cutoff", 1500 }, { "Resonance", 0.5f },
          { "Chord", 2 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Stress: voice stealing", "Two voices for an arpeggio whose notes ring three seconds: every note takes a voice that still sounds. On a sine any click shows: the fade of the stolen voice must not be heard.",
        { { "Volume", -10.1f }, { "Polyphony", 2 }, { "Osc 1 Wave", 0 }, { "Filter Type", 0 }, { "Env 1 Release", 3000 }, { "Pattern", 1 },
          { "Tempo", 160 }, { "Chord", 1 }, { "Root Note", 60 }, { "Note Length", 0.3f } });
    s.addPreset("Stress: glide over two octaves", "One voice sliding up and down two octaves, half a second each move, the filter following the key. The pitch must move in one line: no steps, and no tone that moves the other way as it rises.",
        { { "Volume", 2.7f }, { "Voice Mode", 1 }, { "Glide", 500 }, { "Pattern", 1 }, { "Chord", 3 }, { "Root Note", 36 }, { "Tempo", 70 },
          { "Note Length", 1 }, { "Key Track", 1 }, { "Cutoff", 1200 }, { "Resonance", 0.3f }, { "Osc 2 Level", 0.8f },
          { "Osc 2 Wave", 3 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Stress: everything at once", "Three oscillators with FM and ring, the sub, noise and the sample, four in unison with drift, the saturator, both filters side by side with filter FM, four LFOs, the sequencer and a pitch envelope, on every note of the arpeggio. Nothing may click, stick or drop out.",
        { { "Volume", 3.5f }, { "Osc 2 Level", 0.7f }, { "Osc 2 Wave", 3 }, { "Osc 2 Semitone", 7 }, { "Osc 3 Level", 0.5f },
          { "Osc 3 Wave", 1 }, { "Osc 3 Octave", 1 }, { "Sub Level", 0.5f }, { "Noise Level", 0.1f }, { "Sample Level", 0.5f },
          { "Ring Level", 0.4f }, { "Osc 2 to 1 FM", 0.5f }, { "Unison", 4 }, { "Unison Detune", 25 }, { "Oscillator Phase", 1 },
          { "Analog Drift", 0.5f }, { "Filter Saturation", 0.5f }, { "Cutoff", 900 }, { "Resonance", 0.5f }, { "Drive", 3 },
          { "Env Amount", 3 }, { "Filter FM", 0.5f }, { "Filter 2 Type", 3 }, { "Filter 2 Cutoff", 2500 }, { "Filter 2 Resonance", 0.6f },
          { "Filter Routing", 1 }, { "LFO 1 Rate", 0.5f }, { "Mod 1 Source", 9 }, { "Mod 1 Destination", 20 }, { "Mod 1 Amount", 1 },
          { "LFO 2 Rate", 3 }, { "Mod 2 Source", 10 }, { "Mod 2 Destination", 11 }, { "Mod 2 Amount", 0.3f }, { "LFO 3 Rate", 0.2f },
          { "Mod 3 Source", 15 }, { "Mod 3 Destination", 23 }, { "Mod 3 Amount", 0.6f }, { "LFO 4 Rate", 0.13f },
          { "Mod 4 Source", 16 }, { "Mod 4 Destination", 34 }, { "Mod 4 Amount", 1.5f }, { "Sequencer Step 1", 1 },
          { "Sequencer Step 3", -1 }, { "Sequencer Step 5", 0.5f }, { "Sequencer Step 7", -0.5f }, { "Mod 5 Source", 19 },
          { "Mod 5 Destination", 21 }, { "Mod 5 Amount", 0.3f }, { "Pitch Env Amount", 2 }, { "Pitch Env Decay", 80 },
          { "Env 1 Release", 1500 }, { "Pattern", 1 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Stress: oversampling 4x", "A hard-synced sine swept high through the driven ladder, rendered at four times the rate. Set Oversampling to 1x on the same note: the tones that appear under the sweep are what 4x removes.",
        { { "Volume", -3.1f }, { "Oversampling", 2 }, { "Osc 1 Wave", 0 }, { "Osc 1 Sync", 1 }, { "Mod 1 Source", 12 },
          { "Mod 1 Destination", 2 }, { "Mod 1 Amount", 30 }, { "Env 2 Decay", 1500 }, { "Env 2 Sustain", 0.2f }, { "Resonance", 0.7f },
          { "Drive", 6 }, { "Cutoff", 3000 }, { "Root Note", 72 }, { "Pattern", 2 }, { "Tempo", 60 }, { "Note Length", 0.9f },
          { "Ladder Self Oscillation", 0 } });

    // --- One preset for each part: filters -------------------------------------------
    s.addPreset("Diode ladder acid", "The diode ladder near self-oscillation, opened by its envelope on every note of the arpeggio. Move Resonance to 1: it sings at the cutoff.",
        { { "Volume", 5.1f }, { "Pattern", 1 }, { "Root Note", 36 }, { "Voice Mode", 2 }, { "Glide", 60 }, { "Filter Type", 9 }, { "Cutoff", 300 },
          { "Resonance", 0.85f }, { "Env Amount", 4 }, { "Env 2 Decay", 180 }, { "Env 2 Sustain", 0 }, { "Drive", 2 } });
    s.addPreset("K35 bite", "The K35 low-pass: its resonance grows harsh instead of thin. Compare Filter Type K35 HP on the same chord.",
        { { "Volume", -15 }, { "Filter Type", 10 }, { "Cutoff", 900 }, { "Resonance", 0.8f }, { "Drive", 3 }, { "Osc 2 Level", 0.6f },
          { "Osc 2 Fine", 7 } });
    s.addPreset("SEM sweep", "The two-pole filter of gentle resonance: Filter Morph goes from low-pass through a notch to high-pass, here moved by LFO 3.",
        { { "Volume", -13 }, { "Filter Type", 12 }, { "Cutoff", 1200 }, { "Resonance", 0.6f }, { "Filter Morph", 0.5f }, { "LFO 3 Rate", 0.2f },
          { "Mod 1 Source", 15 }, { "Mod 1 Destination", 33 }, { "Mod 1 Amount", 0.5f } });
    s.addPreset("Comb strings", "Noise and a saw through the comb: Cutoff is its pitch, Resonance how long it rings, Filter Morph damps it.",
        { { "Volume", -4.6f }, { "Filter Type", 13 }, { "Cutoff", 220 }, { "Resonance", 0.92f }, { "Filter Morph", 0.3f }, { "Key Track", 1 },
          { "Noise Level", 0.3f }, { "Osc 1 Level", 0.4f } });
    s.addPreset("Vowels", "The formant filter: Filter Morph walks A E I O U, Cutoff moves the whole mouth (1000 Hz is neutral), Resonance sharpens it.",
        { { "Volume", -6.6f }, { "Filter Type", 14 }, { "Cutoff", 1000 }, { "Resonance", 0.6f }, { "Filter Morph", 0 }, { "LFO 3 Rate", 0.15f },
          { "LFO 3 Shape", 1 }, { "Mod 1 Source", 15 }, { "Mod 1 Destination", 33 }, { "Mod 1 Amount", 1 }, { "Pattern", 2 },
          { "Root Note", 43 }, { "Note Length", 1 } });
    s.addPreset("Filter FM growl", "The cutoff moved at the pitch of the note, two octaves each way. Filter FM is the depth, Filter FM Ratio the pitch of the movement.",
        { { "Volume", -8.7f }, { "Filter Type", 5 }, { "Cutoff", 700 }, { "Resonance", 0.5f }, { "Filter FM", 2 }, { "Filter FM Ratio", 1 },
          { "Pattern", 2 }, { "Root Note", 36 } });
    s.addPreset("Two filters, saturated", "A saturated saw through the ladder and a band-pass side by side. Filter Routing to Serial puts one after the other.",
        { { "Volume", 1.3f }, { "Filter Saturation", 0.6f }, { "Cutoff", 600 }, { "Resonance", 0.4f }, { "Filter 2 Type", 3 }, { "Filter 2 Cutoff", 2400 },
          { "Filter 2 Resonance", 0.7f }, { "Filter Routing", 1 }, { "Ladder Self Oscillation", 0 } });

    // --- Oscillators and wavetables ---------------------------------------------------
    s.addPreset("Through-zero bell", "Oscillator 2, a sine a fifth above, moves the frequency of oscillator 1 through zero: the pitch stays, the tone turns to metal.",
        { { "Volume", -7.6f }, { "Osc 1 Wave", 0 }, { "Osc 2 Wave", 0 }, { "Osc 2 Semitone", 7 }, { "Osc 2 to 1 FM", 1.5f }, { "Filter Type", 0 },
          { "Env 1 Decay", 1500 }, { "Env 1 Sustain", 0 }, { "Env 1 Release", 1500 }, { "Pattern", 1 }, { "Root Note", 60 } });
    s.addPreset("Ring", "Oscillator 1 times oscillator 2, an octave and a fifth apart: only their sum and difference tones are heard.",
        { { "Volume", -11.8f }, { "Osc 1 Wave", 0 }, { "Osc 1 Level", 0 }, { "Osc 2 Wave", 0 }, { "Osc 2 Octave", 1 }, { "Osc 2 Semitone", 7 },
          { "Ring Level", 1 }, { "Filter Type", 0 } });
    s.addPreset("Triangle: curve or line", "A triangle over a triangle sub an octave down, low, through the saturated ladder. Triangle Shape Analog (the default) draws two exponential arcs a cycle, up to 12.5 percent off a straight line; Linear draws straight segments. Their harmonics agree within 0.1 dB, so what differs is the shape: listen to what the saturation makes of each.",
        { { "Volume", -0.8f }, { "Osc 1 Wave", 1 }, { "Sub Level", 0.6f }, { "Sub Wave", 1 }, { "Cutoff", 2000 }, { "Resonance", 0.2f },
          { "Filter Saturation", 0.6f }, { "Pattern", 2 }, { "Root Note", 36 }, { "Tempo", 70 }, { "Note Length", 0.95f },
          { "Ladder Self Oscillation", 0 } });
    s.addPreset("Warp: bend", "The wavetable's phase bent to one side, the amount moved by LFO 3. Try the other WT 1 Warp modes on the same note.",
        { { "Volume", -16.2f }, { "Engine", 2 }, { "WT 1 Warp", 1 }, { "WT 1 Warp Amount", 0.5f }, { "LFO 3 Rate", 0.3f }, { "Mod 1 Source", 15 },
          { "Mod 1 Destination", 32 }, { "Mod 1 Amount", 0.5f }, { "Filter Type", 0 } });
    s.addPreset("Warp: sync sweep", "The table played several times in each period under a window, as a hard-synced oscillator sweeps: no step, no aliasing of the reset.",
        { { "Volume", -4.4f }, { "Engine", 2 }, { "WT 1 Position", 0.4f }, { "WT 1 Warp", 3 }, { "WT 1 Warp Amount", 0.2f }, { "Env 2 Attack", 1500 },
          { "Mod 1 Source", 12 }, { "Mod 1 Destination", 32 }, { "Mod 1 Amount", 0.8f }, { "Filter Type", 0 }, { "Pattern", 2 },
          { "Root Note", 36 }, { "Note Length", 1 } });
    s.addPreset("Warp: squeeze", "The whole cycle played in a part of the period and its end held: the wave narrows as envelope 2 pushes the amount.",
        { { "Volume", -2.9f }, { "Engine", 2 }, { "WT 1 Position", 0.4f }, { "WT 1 Warp", 2 }, { "WT 1 Warp Amount", 0.1f }, { "Env 2 Decay", 800 },
          { "Env 2 Sustain", 0 }, { "Mod 1 Source", 12 }, { "Mod 1 Destination", 32 }, { "Mod 1 Amount", 0.8f }, { "Filter Type", 0 },
          { "Pattern", 1 } });
    s.addPreset("Warp: soft sync", "The table read forward and back several times in each period: where it turns there is no step, so it is rounder than Sync.",
        { { "Volume", -5.2f }, { "Engine", 2 }, { "WT 1 Position", 0.4f }, { "WT 1 Warp", 4 }, { "WT 1 Warp Amount", 0.2f }, { "LFO 3 Rate", 0.2f },
          { "Mod 1 Source", 15 }, { "Mod 1 Destination", 32 }, { "Mod 1 Amount", 0.6f }, { "Filter Type", 0 }, { "Pattern", 2 },
          { "Root Note", 36 }, { "Note Length", 1 } });
    s.addPreset("Warp: phase distortion", "A sine read at an uneven pace: with the amount it turns toward a saw, as the phase distortion synthesizers did.",
        { { "Volume", -8.3f }, { "Engine", 2 }, { "WT 1 Warp", 5 }, { "WT 1 Warp Amount", 0.2f }, { "Env 2 Decay", 600 }, { "Env 2 Sustain", 0 },
          { "Mod 1 Source", 12 }, { "Mod 1 Destination", 32 }, { "Mod 1 Amount", 0.8f }, { "Filter Type", 0 }, { "Pattern", 1 } });
    s.addPreset("Warp: formant", "The table squeezed into part of the period under a raised cosine: a formant that stays put while the note moves.",
        { { "Volume", -2 }, { "Engine", 2 }, { "WT 1 Position", 0.4f }, { "WT 1 Warp", 6 }, { "WT 1 Warp Amount", 0.5f }, { "Filter Type", 0 },
          { "Pattern", 1 }, { "Root Note", 36 } });

    // --- Six operators ----------------------------------------------------------------
    s.addPreset("FM 6 brass", "A stack of four (algorithm 1) with feedback on the top operator, the modulators opening with the attack. At 1x its alias is 63 dB down against a render at 768 kHz (it was 39 dB down).",
        { { "Volume", -11.6f }, { "Engine", 3 }, { "FM 6 Algorithm", 0 }, { "Op 1 Level", 0.8f }, { "Op 2 Level", 0.3f }, { "Op 2 Attack", 80 },
          { "Op 3 Level", 0.8f }, { "Op 4 Level", 0.35f }, { "Op 4 Attack", 120 }, { "Op 5 Level", 0.3f }, { "Op 5 Attack", 160 },
          { "Op 6 Level", 0.3f }, { "FM Feedback", 0.4f }, { "Filter Type", 0 } });
    s.addPreset("FM 6 deep stack", "Four modulators at level 0.5 (index 2 pi each) on C5, at FM Rate High (6.14 MHz): what lies between the harmonics is 120 dB under the note against a render at 98.3 MHz. Switch FM Rate to Standard to hear what folds back from past 96 kHz: 10 dB under the note, a rough haze over the tone.",
        { { "Volume", -1.7f }, { "Engine", 3 }, { "FM 6 Algorithm", 0 }, { "Op 2 Level", 0.5f }, { "Op 2 Ratio", 3 }, { "Op 3 Level", 1 },
          { "Op 3 Ratio", 2 }, { "Op 4 Level", 0.5f }, { "Op 4 Ratio", 5 }, { "Op 5 Level", 0.5f }, { "Op 5 Ratio", 7 },
          { "Op 6 Level", 0.5f }, { "Op 6 Ratio", 11 }, { "FM Rate", 1 }, { "Filter Type", 0 }, { "Pattern", 2 }, { "Root Note", 72 } });

    // --- Modulation sources -----------------------------------------------------------
    s.addPreset("Drawn envelope", "MSEG 1, four points with a loop, draws the cutoff: up fast, a dip, up again and down, repeating while the chord is held.",
        { { "Volume", -7.1f }, { "Cutoff", 300 }, { "Resonance", 0.4f }, { "MSEG 1 Points", 4 }, { "MSEG 1 Loop", 1 }, { "MSEG 1 Loop Start", 1 },
          { "MSEG 1 Loop End", 4 }, { "MSEG 1 Time 1", 60 }, { "MSEG 1 Level 1", 1 }, { "MSEG 1 Time 2", 200 },
          { "MSEG 1 Level 2", 0.3f }, { "MSEG 1 Time 3", 300 }, { "MSEG 1 Level 3", 0.8f }, { "MSEG 1 Curve 3", 0.5f },
          { "MSEG 1 Time 4", 500 }, { "MSEG 1 Level 4", 0 }, { "Mod 1 Source", 17 }, { "Mod 1 Destination", 20 },
          { "Mod 1 Amount", 4 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Step sequencer", "Eight steps at the tempo move the cutoff of a held chord; Sequencer Glide slides from one step to the next.",
        { { "Volume", -6.8f }, { "Cutoff", 400 }, { "Resonance", 0.5f }, { "Sequencer Steps", 8 }, { "Sequencer Tempo Sync", 1 }, { "Sequencer Division", 11 },
          { "Sequencer Step 1", 1 }, { "Sequencer Step 2", 0.2f }, { "Sequencer Step 3", 0.6f }, { "Sequencer Step 4", -0.2f },
          { "Sequencer Step 5", 0.8f }, { "Sequencer Step 6", 0 }, { "Sequencer Step 7", 0.5f }, { "Sequencer Step 8", -0.5f },
          { "Mod 1 Source", 19 }, { "Mod 1 Destination", 20 }, { "Mod 1 Amount", 3 }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Four LFOs", "LFO 3 pans, LFO 4 bends the wavetable position, beside the two there were: sixteen routes are free in the Matrix tab.",
        { { "Volume", -14.4f }, { "Engine", 2 }, { "WT 1 Position", 0.3f }, { "LFO 3 Rate", 0.4f }, { "LFO 4 Rate", 0.11f }, { "LFO 4 Shape", 1 },
          { "Mod 1 Source", 15 }, { "Mod 1 Destination", 23 }, { "Mod 1 Amount", 0.8f }, { "Mod 9 Source", 16 },
          { "Mod 9 Destination", 12 }, { "Mod 9 Amount", 0.4f }, { "Filter Type", 0 } });

    // --- Expression and tuning --------------------------------------------------------
    s.addPreset("One note bends", "Move Root Bend, Root Pressure and Root Timbre in the Play tab: only the chord's root follows. Pressure opens its filter, Timbre moves its pulse width.",
        { { "Volume", -11.1f }, { "Osc 1 Wave", 3 }, { "Cutoff", 900 }, { "Resonance", 0.3f }, { "Note Bend Range", 12 }, { "Root Bend", 0.1667f },
          { "Mod 1 Source", 5 }, { "Mod 1 Destination", 20 }, { "Mod 1 Amount", 3 }, { "Mod 2 Source", 20 },
          { "Mod 2 Destination", 11 }, { "Mod 2 Amount", 0.4f }, { "Ladder Self Oscillation", 0 } });
    s.addPreset("Just intonation", "A major seventh chord with Tuning on Just: the thirds stop beating. Switch Tuning to Equal to compare, or to 19 Equal Steps.",
        { { "Volume", -12.4f }, { "Tuning", 1 }, { "Chord", 1 }, { "Root Note", 48 }, { "Osc 1 Wave", 2 }, { "Cutoff", 2500 } });

    // --- Grains -----------------------------------------------------------------------
    s.addPreset("Grain cloud", "Grains of the Lab's own plucked recording: Grain Position is where they are taken, Grain Spray scatters them, Grain Size and Grain Density shape the cloud.",
        { { "Volume", -0.9f }, { "Engine", 7 }, { "Filter Type", 0 }, { "Grain Size", 120 }, { "Grain Density", 40 }, { "Grain Position", 0.05f },
          { "Grain Spray", 0.3f }, { "Unison Spread", 1 }, { "Env 1 Attack", 300 }, { "Env 1 Release", 1500 }, { "Root Note", 60 } });
    // -- more synthesizer presets --
}

/// Adds the presets of every effect that has them.
inline void addLabPresets(std::vector<EffectSlot>& all)
{
    // --- Instrument ---------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Synthesizer")) addSynthesizerPresets(*s);

    // --- Filters ------------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Filter"))
    {
        s->addPreset("Resonant low-pass", "A 24 dB/oct low-pass with a peak at its corner. Move Frequency.",
            { { "Type", 0 }, { "Frequency", 800 }, { "Resonance", 6 }, { "Slope", 24 } });
        s->addPreset("Rumble cut, 48 dB/oct", "Everything under 60 Hz goes.",
            { { "Type", 1 }, { "Frequency", 60 }, { "Slope", 48 } });
        s->addPreset("Telephone", "A narrow band-pass around 1.5 kHz.",
            { { "Type", 2 }, { "Frequency", 1500 }, { "Resonance", 1.2f } });
        s->addPreset("Tilt, brighter", "The whole band leans towards the top around 1 kHz.",
            { { "Type", 8 }, { "Frequency", 1000 }, { "Gain", 4 } });
        s->addPreset("Driven ladder structure", "The same low-pass through the ladder structure with its nonlinearity.",
            { { "Type", 0 }, { "Frequency", 1200 }, { "Resonance", 3 }, { "Slope", 24 }, { "Nonlinearity", 0.6f }, { "Structure", 1 } });
    }

    if (EffectSlot* s = findSlot(all, "Equalizer"))
    {
        s->addPreset("Smile", "Shelves up at both ends and a little off the low mids.",
            { { "Band 1 Type", 1 }, { "Band 1 Freq", 90 }, { "Band 1 Gain", 4 },
              { "Band 2 Freq", 400 }, { "Band 2 Gain", -2 }, { "Band 2 Q", 0.8f },
              { "Band 4 Type", 2 }, { "Band 4 Freq", 9000 }, { "Band 4 Gain", 4 } });
        s->addPreset("Smile at the same loudness", "The smile with its loudness taken back (Loudness Compensation): it changes the colour, not the level. Compare it off.",
            { { "Loudness Compensation", 1 }, { "Band 1 Type", 1 }, { "Band 1 Freq", 90 }, { "Band 1 Gain", 4 },
              { "Band 2 Freq", 400 }, { "Band 2 Gain", -2 }, { "Band 2 Q", 0.8f },
              { "Band 4 Type", 2 }, { "Band 4 Freq", 9000 }, { "Band 4 Gain", 4 } });
        s->addPreset("Smile, linear phase", "The same curve with no phase shift (Phase Mode). Compare with Minimum on transients.",
            { { "Phase Mode", 1 }, { "Band 1 Type", 1 }, { "Band 1 Freq", 90 }, { "Band 1 Gain", 4 },
              { "Band 2 Freq", 400 }, { "Band 2 Gain", -2 }, { "Band 2 Q", 0.8f },
              { "Band 4 Type", 2 }, { "Band 4 Freq", 9000 }, { "Band 4 Gain", 4 } });
        s->addPreset("Resonant low shelf", "A low shelf with Q 2: it rises over its plateau next to the corner. Toggle Resonant Shelves.",
            { { "Analog Response", 1 }, { "Resonant Shelves", 1 }, { "Band 1 Type", 1 }, { "Band 1 Freq", 100 },
              { "Band 1 Gain", 8 }, { "Band 1 Q", 2 } });
        s->addPreset("Steep cuts, 60 dB/oct", "Analog cuts of any slope at both ends. Move the two Slope controls.",
            { { "Analog Response", 1 }, { "Band 1 Type", 4 }, { "Band 1 Freq", 60 }, { "Band 1 Slope", 60 },
              { "Band 4 Type", 3 }, { "Band 4 Freq", 14000 }, { "Band 4 Slope", 60 } });
        s->addPreset("Flat-top bell, order 2.5", "A bell between the second and the third order. Move Band 2 Order from 1 to 6.",
            { { "Analog Response", 1 }, { "Band 2 Freq", 800 }, { "Band 2 Gain", 9 }, { "Band 2 Q", 1.5f }, { "Band 2 Order", 2.5f } });
        s->addPreset("High bell near the top", "A bell at 16 kHz: toggle Matched Bells and Analog Response to hear the top octave.",
            { { "Band 4 Freq", 16000 }, { "Band 4 Gain", 10 }, { "Band 4 Q", 1.2f }, { "Matched Bells", 1 } });
        s->addPreset("Mid weight, wide top", "Lows up in the middle only, highs up on the sides only (Band Channels).",
            { { "Band 1 Type", 1 }, { "Band 1 Freq", 120 }, { "Band 1 Gain", 3 }, { "Band 1 Channels", 3 },
              { "Band 4 Type", 2 }, { "Band 4 Freq", 6000 }, { "Band 4 Gain", 5 }, { "Band 4 Channels", 4 } });
        s->addPreset("Second-order tilt", "A tilt of order 2 around 1 kHz, steeper through the middle.",
            { { "Analog Response", 1 }, { "Band 2 Type", 7 }, { "Band 2 Freq", 1000 }, { "Band 2 Gain", 4 }, { "Band 2 Order", 2 } });
    }

    if (EffectSlot* s = findSlot(all, "Ladder Filter"))
    {
        s->addPreset("Squelch", "A 24 dB/oct low-pass close to self-oscillation, driven at its input.",
            { { "Cutoff", 600 }, { "Resonance", 0.85f }, { "Drive", 9 }, { "Mode", 3 }, { "Saturation", 2 } });
        s->addPreset("Warm low-pass", "Gentle resonance and a little drive. Compare the three Saturation models.",
            { { "Cutoff", 2500 }, { "Resonance", 0.3f }, { "Drive", 4 }, { "Mode", 3 }, { "Saturation", 1 } });
        s->addPreset("Band-pass voice", "The band-pass output with a strong peak. Move Cutoff.",
            { { "Cutoff", 1200 }, { "Resonance", 0.7f }, { "Mode", 4 } });
    }

    if (EffectSlot* s = findSlot(all, "SVF Filter"))
    {
        s->addPreset("Resonant band-pass", "A narrow band-pass. Move Cutoff.",
            { { "Cutoff", 1000 }, { "Q", 6 }, { "Mode", 2 } });
        s->addPreset("Notch", "A narrow cut at 1 kHz.",
            { { "Cutoff", 1000 }, { "Q", 4 }, { "Mode", 3 } });
        s->addPreset("High shelf up", "Six decibels over 5 kHz.",
            { { "Cutoff", 5000 }, { "Gain", 6 }, { "Mode", 7 } });
    }

    if (EffectSlot* s = findSlot(all, "Dynamic EQ"))
    {
        s->addPreset("De-ess, band 2", "Band 2 cuts up to 10 dB at 6.5 kHz when the sibilance passes the threshold.",
            { { "B1 Above Ratio", 1 }, { "B2 Freq", 6500 }, { "B2 Q", 2 }, { "B2 Threshold", -30 },
              { "B2 Above Ratio", 4 }, { "B2 Above Amount", -10 }, { "B2 Above Attack", 1 }, { "B2 Above Release", 60 } });
        s->addPreset("Tame boomy lows", "Band 1 holds the low mids down only when they build up.",
            { { "B2 Above Ratio", 1 }, { "B1 Freq", 140 }, { "B1 Q", 1.2f }, { "B1 Threshold", -28 },
              { "B1 Above Ratio", 3 }, { "B1 Above Amount", -8 } });
        s->addPreset("Low mids give way to the kick", "Band 1 acts at 300 Hz and listens to 45-90 Hz (Own Zone). Set Hear Key to Band 1 to hear the zone.",
            { { "B2 Above Ratio", 1 }, { "B1 Freq", 300 }, { "B1 Q", 1 }, { "B1 Threshold", -30 },
              { "B1 Above Ratio", 4 }, { "B1 Above Amount", -9 }, { "B1 Above Attack", 2 }, { "B1 Above Release", 120 },
              { "B1 Own Zone", 1 }, { "B1 Zone Low", 45 }, { "B1 Zone High", 90 } });
        s->addPreset("Presence lifted when quiet", "Band 2 raises 4 kHz under the threshold and leaves it alone over it.",
            { { "B1 Above Ratio", 1 }, { "B2 Freq", 4000 }, { "B2 Q", 0.8f }, { "B2 Threshold", -35 },
              { "B2 Above Ratio", 1 }, { "B2 Below Ratio", 2 }, { "B2 Below Amount", 6 } });
        s->addPreset("Program timing, relative threshold", "Band 1 times itself from its frequency and counts its threshold from its own recent level.",
            { { "B2 Above Ratio", 1 }, { "B1 Freq", 250 }, { "B1 Q", 1.5f }, { "B1 Timing", 1 }, { "B1 Relative Thr", 1 },
              { "B1 Threshold", -8 }, { "B1 Above Ratio", 4 }, { "B1 Above Amount", -9 }, { "B1 Knee", -1 } });
        s->addPreset("De-ess, mixed bands", "The de-esser with fixed filters mixed by the gain (Mixed Bands). Compare with it off.",
            { { "Mixed Bands", 1 }, { "B1 Above Ratio", 1 }, { "B2 Freq", 6500 }, { "B2 Q", 2 }, { "B2 Threshold", -30 },
              { "B2 Above Ratio", 4 }, { "B2 Above Amount", -10 }, { "B2 Above Attack", 1 }, { "B2 Above Release", 60 } });
        s->addPreset("De-ess, linear phase", "The same cut with no phase shift (it adds latency).",
            { { "Linear Phase", 1 }, { "B1 Above Ratio", 1 }, { "B2 Freq", 6500 }, { "B2 Q", 2 }, { "B2 Threshold", -30 },
              { "B2 Above Ratio", 4 }, { "B2 Above Amount", -10 }, { "B2 Above Attack", 1 }, { "B2 Above Release", 60 } });
        s->addPreset("Sides only: tame harsh width", "Band 2 works on the sides alone (Channels) around 3 kHz.",
            { { "B1 Above Ratio", 1 }, { "B2 Freq", 3000 }, { "B2 Q", 1.2f }, { "B2 Channels", 4 }, { "B2 Threshold", -34 },
              { "B2 Above Ratio", 3 }, { "B2 Above Amount", -8 } });
    }

    // --- Dynamics -----------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Compressor"))
    {
        s->addPreset("Vocal levelling", "3:1 with a wide knee and the analytic makeup. Compare Program Release at 0 and Release Landing at 0.",
            { { "Threshold", -24 }, { "Ratio", 3 }, { "Attack", 8 }, { "Release", 120 }, { "Knee", 12 },
              { "Detector", 4 }, { "Auto Makeup", 3 }, { "Program Release", 0.6f }, { "Release Landing", 200 } });
        s->addPreset("Drum bus punch", "A slow attack lets the hit through; Attack Emphasis deepens the leading edge. Parallel at 70 %.",
            { { "Threshold", -18 }, { "Ratio", 4 }, { "Attack", 25 }, { "Release", 80 }, { "Knee", 4 },
              { "Attack Emphasis", 0.5f }, { "Mix", 0.7f }, { "Auto Makeup", 1 } });
        s->addPreset("FET limiting, with colour", "The FET character at 12:1 with its fastest attack and its second harmonic (Color). Precision High cleans the top.",
            { { "Character", 2 }, { "Threshold", -20 }, { "Ratio", 12 }, { "Attack", 0.3f }, { "Release", 100 },
              { "Knee", 0 }, { "Color", 1 }, { "Precision", 1 }, { "Makeup", 6 } });
        s->addPreset("Opto, three-stage cell", "The optical character with its medium memory: hold a note, then stop, and hear the release in stretches.",
            { { "Character", 1 }, { "Threshold", -22 }, { "Ratio", 4 }, { "Release", 300 }, { "Opto Cell", 1 }, { "Auto Makeup", 2 } });
        s->addPreset("Varimu glue, push-pull colour", "A gentle 2:1 whose ratio grows with level; Color applies the gain through a push-pull pair.",
            { { "Character", 3 }, { "Threshold", -18 }, { "Ratio", 2 }, { "Attack", 30 }, { "Release", 400 },
              { "Knee", 12 }, { "Color", 0.6f }, { "Auto Makeup", 1 } });
        s->addPreset("Layered", "Two layers: one that levels slowly under one that catches peaks.",
            { { "Character", 4 }, { "Threshold", -20 }, { "Ratio", 4 }, { "Attack", 5 }, { "Release", 150 }, { "Auto Makeup", 1 } });
        s->addPreset("Two ways: loud down, quiet up", "Mode Both: 3:1 over -18 dB and a lift of up to 8 dB under -43 dB. Listen to tails and room.",
            { { "Mode", 2 }, { "Threshold", -18 }, { "Ratio", 3 }, { "Attack", 10 }, { "Release", 200 }, { "Detector", 4 },
              { "Lift Below", 25 }, { "Lift Ratio", 2 }, { "Lift Range", 8 } });
        s->addPreset("Leveler", "Mode Leveler: no ratio and no knee, the output settles on the threshold. Range 12 dB with the local bend.",
            { { "Mode", 3 }, { "Threshold", -14 }, { "Attack", 15 }, { "Release", 300 }, { "Detector", 4 },
              { "Range", 12 }, { "Range Shape", 2 }, { "Auto Makeup", 1 } });
        s->addPreset("Reduction that keeps the top", "Tone High at -2 dB: the more it compresses, the more of the top it leaves. Compare -2, 0 and +2.",
            { { "Threshold", -26 }, { "Ratio", 6 }, { "Attack", 5 }, { "Release", 150 }, { "Detector", 4 },
              { "Tone High", -2 }, { "Makeup", 6 } });
        s->addPreset("Vintage control path", "A lead-lag network, a leak of the control and an asymmetric detector. Turn each to 0 to hear what it adds.",
            { { "Threshold", -24 }, { "Ratio", 6 }, { "Attack", 1 }, { "Release", 60 }, { "Knee", 0 },
              { "Network Depth", 6 }, { "Network Corner", 8 }, { "Control Leak", 0.6f }, { "Detector Asymmetry", 0.3f }, { "Makeup", 6 } });
        s->addPreset("Detector that drifts", "The asymmetric detector with its balance wandering slowly at random: the colour of the gain comes and goes over seconds. Compare Detector Drift at 0.",
            { { "Threshold", -24 }, { "Ratio", 6 }, { "Attack", 1 }, { "Release", 60 }, { "Knee", 0 },
              { "Detector Asymmetry", 0.2f }, { "Detector Drift", 1 }, { "Makeup", 6 } });
        s->addPreset("Middle only", "Route Mid: the centre is compressed and the sides pass untouched.",
            { { "Route", 2 }, { "Threshold", -22 }, { "Ratio", 4 }, { "Attack", 10 }, { "Release", 150 }, { "Detector", 4 } });
        s->addPreset("Sides ducked by the middle", "Route Mid keys Side: the width closes while the centre is loud.",
            { { "Route", 4 }, { "Threshold", -26 }, { "Ratio", 4 }, { "Attack", 5 }, { "Release", 200 }, { "Detector", 4 } });
        s->addPreset("Mid + side, leaning to the middle", "Both parts compressed, the sides with 40 % of their reduction: the centre is held and the width breathes less. Sweep Mid/Side Focus from -1 to 1 while it plays: nothing steps.",
            { { "Route", 1 }, { "Mid/Side Focus", -0.6f }, { "Threshold", -24 }, { "Ratio", 4 }, { "Attack", 10 }, { "Release", 150 }, { "Detector", 4 } });
        s->addPreset("Key bell on the sides", "The key's bell at 6 kHz, +12 dB, heard only in the sides: wide cymbals pull the gain down, a centred voice with the same brightness does not. Compare Key Bell On at Both channels.",
            { { "Threshold", -24 }, { "Ratio", 4 }, { "Attack", 5 }, { "Release", 150 }, { "Key Bell Freq", 6000 }, { "Key Bell Gain", 12 }, { "Key Bell Q", 1 }, { "Key Bell On", 2 } });
        s->addPreset("Key low cut on the middle", "The key's low cut at 150 Hz only on the middle: a centred kick no longer pumps the mix, a wide bass still does. Compare Key Low Cut On at Both channels.",
            { { "Threshold", -24 }, { "Ratio", 3 }, { "Attack", 10 }, { "Release", 120 }, { "Key Low Cut", 150 }, { "Key Low Cut Slope", 24 }, { "Key Low Cut On", 1 } });
        s->addPreset("Lookahead as a ramp", "A 5 ms lookahead that brings the reduction in along a ramp, with every peak held 20 ms.",
            { { "Threshold", -16 }, { "Ratio", 20 }, { "Attack", 0.1f }, { "Release", 80 }, { "Knee", 0 },
              { "Max Lookahead", 5 }, { "Lookahead", 5 }, { "Lookahead Shape", 1 }, { "Hold", 20 }, { "Hold Mode", 1 } });
        s->addPreset("Parallel crush", "Heavy compression mixed in at 35 %.",
            { { "Threshold", -35 }, { "Ratio", 12 }, { "Attack", 2 }, { "Release", 80 }, { "Mix", 0.35f }, { "Makeup", 6 } });
        s->addPreset("Colour stage after", "A clean 4:1 followed by the analog colour stage.",
            { { "Threshold", -20 }, { "Ratio", 4 }, { "Colour Stage", 2 }, { "Stage Drive", 9 }, { "Stage Emphasis", 6 }, { "Stage Asymmetry", 0.3f } });
    }

    if (EffectSlot* s = findSlot(all, "Limiter"))
    {
        s->addPreset("Transparent master", "4 dB into a true-peak ceiling of -1 dB.",
            { { "Input Gain", 4 }, { "Ceiling", -1 }, { "Release", 100 }, { "Lookahead", 3 }, { "True Peak", 1 }, { "Adaptive Release", 1 } });
        s->addPreset("Loud", "9 dB in, every peak held, the precise true-peak reading. Compare Gain Precision High.",
            { { "Input Gain", 9 }, { "Ceiling", -0.3f }, { "Release", 60 }, { "Lookahead", 5 }, { "True Peak", 1 },
              { "Hold Every Peak", 1 }, { "True Peak High Precision", 1 } });
        s->addPreset("Fast and gritty", "A short lookahead and a fast release: the limiter is heard working.",
            { { "Input Gain", 8 }, { "Release", 20 }, { "Lookahead", 1 }, { "Adaptive Release", 0 } });
    }

    if (EffectSlot* s = findSlot(all, "Noise Gate"))
    {
        s->addPreset("Tight drum gate", "Opens fast, closes 60 dB.",
            { { "Threshold", -30 }, { "Attack", 0.5f }, { "Hold", 40 }, { "Release", 80 }, { "Range", -60 } });
        s->addPreset("Gentle, 10 dB", "Takes 10 dB off what lies under the threshold.",
            { { "Threshold", -45 }, { "Attack", 2 }, { "Hold", 100 }, { "Release", 200 }, { "Range", -10 } });
        s->addPreset("Frequency gate", "Closes the top first instead of the level (Gate Mode).",
            { { "Gate Mode", 1 }, { "Threshold", -40 }, { "Hold", 60 }, { "Release", 150 }, { "Range", -60 } });
        s->addPreset("Keyed to the lows", "The key is cut over 500 Hz: only the low hits open it. Key Listen plays the key.",
            { { "Threshold", -35 }, { "Hold", 60 }, { "Range", -60 }, { "Key High Cut", 500 } });
        s->addPreset("Key low cut on the middle", "The key's low cut at 200 Hz only on the middle: a centred bass no longer holds the gate open, a wide one still does. Compare Key Low Cut On at Both channels.",
            { { "Threshold", -35 }, { "Hold", 40 }, { "Release", 80 }, { "Range", -60 }, { "Key Low Cut", 200 }, { "Key Low Cut On", 1 } });
    }

    if (EffectSlot* s = findSlot(all, "Expander"))
    {
        s->addPreset("Gentle, 2:1", "Quiet passages go down twice as fast, up to 20 dB.",
            { { "Threshold", -40 }, { "Ratio", 2 }, { "Range", -20 } });
        s->addPreset("Tight, 4:1", "A firm expansion with a fast attack.",
            { { "Threshold", -35 }, { "Ratio", 4 }, { "Attack", 1 }, { "Release", 80 }, { "Range", -40 } });
        s->addPreset("Key low cut on the middle", "The key's low cut at 200 Hz only on the middle: a centred bass no longer holds the expander open, a wide one still does. Compare Key Low Cut On at Both channels.",
            { { "Threshold", -35 }, { "Ratio", 4 }, { "Attack", 1 }, { "Release", 80 }, { "Range", -40 }, { "Key Low Cut", 200 }, { "Key Low Cut On", 1 } });
    }

    if (EffectSlot* s = findSlot(all, "Transient Designer"))
    {
        s->addPreset("More snap", "Attacks up, a little less sustain.", { { "Attack", 60 }, { "Sustain", -10 } });
        s->addPreset("Softer and longer", "Attacks down, sustain up.", { { "Attack", -40 }, { "Sustain", 50 } });
        s->addPreset("Room out", "The tails of the hits go down.", { { "Sustain", -70 } });
    }

    if (EffectSlot* s = findSlot(all, "De-Esser"))
    {
        s->addPreset("Vocal, 6.5 kHz", "Up to 9 dB off the sibilance. Hear Removed plays what it takes.",
            { { "Frequency", 6500 }, { "Bandwidth", 1 }, { "Threshold", -30 }, { "Reduction", 9 }, { "Mixed Bell", 1 } });
        s->addPreset("Wide and gentle", "A band two octaves wide and 5 dB at most.",
            { { "Frequency", 5500 }, { "Bandwidth", 2 }, { "Threshold", -28 }, { "Reduction", 5 }, { "Release", 40 } });
        s->addPreset("Automatic threshold", "The threshold follows the level of the programme.",
            { { "Frequency", 6500 }, { "Auto Threshold", 1 }, { "Threshold", -12 }, { "Reduction", 8 } });
    }

    if (EffectSlot* s = findSlot(all, "Multiband Compressor"))
    {
        s->addPreset("Master glue", "Three bands at 2:1.",
            { { "Low Thresh", -24 }, { "Low Ratio", 2 }, { "Mid Thresh", -24 }, { "Mid Ratio", 2 },
              { "High Thresh", -24 }, { "High Ratio", 2 }, { "Attack", 30 }, { "Release", 200 } });
        s->addPreset("Tight lows", "Only the low band works hard.",
            { { "XOver Low", 120 }, { "Low Thresh", -28 }, { "Low Ratio", 5 }, { "Mid Ratio", 1.5f }, { "High Ratio", 1.5f } });
        s->addPreset("Glue, linear-phase split", "The same with a crossover that does not shift the phase.",
            { { "Crossover", 1 }, { "Low Thresh", -24 }, { "Low Ratio", 2 }, { "Mid Thresh", -24 }, { "Mid Ratio", 2 },
              { "High Thresh", -24 }, { "High Ratio", 2 }, { "Attack", 30 }, { "Release", 200 } });
        s->addPreset("De-harsh highs", "Only the top band, from 4 kHz.",
            { { "XOver High", 4000 }, { "Low Ratio", 1 }, { "Mid Ratio", 1 }, { "High Thresh", -30 }, { "High Ratio", 4 } });
        s->addPreset("Glue, balanced tree", "The glue with the splits as a balanced tree. Switch Crossover Topology to compare: the sum is the same.",
            { { "Crossover Topology", 1 }, { "Low Thresh", -24 }, { "Low Ratio", 2 }, { "Mid Thresh", -24 }, { "Mid Ratio", 2 },
              { "High Thresh", -24 }, { "High Ratio", 2 }, { "Attack", 30 }, { "Release", 200 } });
    }

    // --- Distortion ---------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Saturation"))
    {
        s->addPreset("Tube warmth", "12 dB into the tube curve at 4x, level kept (Drive Compensation).",
            { { "Algorithm", 0 }, { "Drive", 12 }, { "Oversampling", 2 }, { "Antialiasing", 2 }, { "Drive Compensation", 1 } });
        s->addPreset("Tape glue", "The tape curve.",
            { { "Algorithm", 1 }, { "Drive", 10 }, { "Oversampling", 2 }, { "Drive Compensation", 1 } });
        s->addPreset("Transformer weight", "The lows saturate first.",
            { { "Algorithm", 2 }, { "Drive", 14 }, { "Oversampling", 2 }, { "Drive Compensation", 1 } });
        s->addPreset("Exciter air", "Harmonics of the top, mixed in at 40 %.",
            { { "Algorithm", 5 }, { "Drive", 8 }, { "Mix", 0.4f }, { "Oversampling", 2 } });
        s->addPreset("Wavefolder", "Folds over the top of the wave. Move Drive.",
            { { "Algorithm", 6 }, { "Drive", 18 }, { "Oversampling", 3 }, { "Drive Compensation", 1 } });
        s->addPreset("Short oversampling (audible band)",
            "4x with a first stage that keeps 20 kHz and stops its image: less latency, the same sound under 20 kHz. Switch Oversampling Band to Preset and back: nothing should change to the ear.",
            { { "Algorithm", 0 }, { "Drive", 14 }, { "Oversampling", 2 }, { "Oversampling Band", 1 }, { "Drive Compensation", 1 } });
        s->addPreset("Curve, hard and uneven", "The curve with three controls: hardness, curvature and asymmetry.",
            { { "Algorithm", 10 }, { "Drive", 12 }, { "Curve Hardness", 0.6f }, { "Curve Asymmetry", 0.4f },
              { "Oversampling", 2 }, { "Drive Compensation", 1 } });
        s->addPreset("Level tracking", "The drive follows the level of the programme: the dynamics stay. Compare Level Tracking at 0.",
            { { "Algorithm", 3 }, { "Drive", 18 }, { "Level Tracking", 0.7f }, { "Tracking Corner", 200 }, { "Drive Compensation", 1 } });
        s->addPreset("Comb loop", "A tuned resonance around the curve at 220 Hz. Move Comb Loop Freq.",
            { { "Algorithm", 0 }, { "Drive", 10 }, { "Comb Loop", 0.6f }, { "Comb Loop Freq", 220 }, { "Comb Loop Closing", 1 },
              { "Drive Compensation", 1 } });
        s->addPreset("Minimum-phase oversampling", "The tube curve at 8x with minimum-phase filters (no pre-ringing, no latency of the linear ones).",
            { { "Algorithm", 0 }, { "Drive", 14 }, { "Oversampling", 3 }, { "Oversampling Mode", 1 }, { "Drive Compensation", 1 } });
        s->addPreset("Valve base curve", "The Curve controls over the valve base: the two halves bend differently (even harmonics). Switch Curve Base to Tanh to compare.",
            { { "Algorithm", 10 }, { "Curve Base", 5 }, { "Drive", 12 }, { "Oversampling", 2 }, { "Drive Compensation", 1 } });
        s->addPreset("Rectifier, an octave up", "The rectifier base turns the negative half back up: an octave over the note.",
            { { "Algorithm", 10 }, { "Curve Base", 6 }, { "Drive", 18 }, { "Oversampling", 2 }, { "Drive Compensation", 1 } });
        s->addPreset("Drive leaning left", "The left channel driven about 5 dB harder and the right 5 dB less, each brought back to its level. Move Drive Pan.",
            { { "Algorithm", 3 }, { "Drive", 14 }, { "Drive Pan", -0.8f }, { "Drive Compensation", 1 } });
        s->addPreset("Tone after the curve", "The tube curve with the lows lifted and the harsh mids and top taken down after it. Move the four tone gains.",
            { { "Algorithm", 0 }, { "Drive", 14 }, { "Oversampling", 2 }, { "Drive Compensation", 1 },
              { "Low Shelf", 4 }, { "High Mid", -4 }, { "High Mid Freq", 3000 }, { "High Shelf", -3 } });
    }

    if (EffectSlot* s = findSlot(all, "Multiband Saturation"))
    {
        s->addPreset("Thick lows, clean top", "The tube curve on the lows and the mids only.",
            { { "Bands", 3 }, { "Algorithm", 0 }, { "B1 Drive", 14 }, { "B2 Drive", 6 }, { "B3 Drive", 0 } });
        s->addPreset("Mid crunch", "Only the middle band, mixed in at 70 %.",
            { { "Bands", 3 }, { "Algorithm", 3 }, { "B2 Drive", 20 }, { "Mix", 0.7f } });
        s->addPreset("Bright top band", "Four bands; the exciter on the highest, 3 dB down.",
            { { "Bands", 4 }, { "Algorithm", 5 }, { "B4 Drive", 12 }, { "B4 Level", -3 } });
        s->addPreset("All bands into the output clip", "Every band driven, and a clipper at -1 dB after the sum.",
            { { "Bands", 3 }, { "B1 Drive", 12 }, { "B2 Drive", 12 }, { "B3 Drive", 12 }, { "Output Clip", 1 }, { "Output Ceiling", -1 } });
        s->addPreset("Short oversampling (audible band)",
            "Every band's oversampler with a first stage fitted to the rate. Switch Oversampling Band to compare.",
            { { "Bands", 3 }, { "Algorithm", 0 }, { "B1 Drive", 12 }, { "B2 Drive", 10 }, { "B3 Drive", 8 }, { "Oversampling Band", 1 } });
        s->addPreset("Gentle split, 6 dB/oct", "Wide crossovers: the bands overlap and the split is hardly heard.",
            { { "Bands", 3 }, { "Crossover Slope", 0 }, { "B1 Drive", 10 }, { "B3 Drive", 8 } });
        s->addPreset("Four bands, balanced tree", "The splits arranged as a balanced tree: fewer phase corrections, the same sum. Switch Crossover Topology to compare, and move Bands: nothing steps.",
            { { "Bands", 4 }, { "Crossover Topology", 1 }, { "B1 Drive", 10 }, { "B2 Drive", 8 }, { "B3 Drive", 6 }, { "B4 Drive", 4 } });
    }

    if (EffectSlot* s = findSlot(all, "Lo-Fi"))
    {
        s->addPreset("8 bits", "8 bits at 11 kHz.", { { "Bits", 8 }, { "Rate", 11025 }, { "Rate Filter", 1 } });
        s->addPreset("Dusty sampler", "12 bits at 22 kHz with dither and a little smear.",
            { { "Bits", 12 }, { "Rate", 22050 }, { "Rate Filter", 1 }, { "Dither", 1 }, { "Smear", 0.2f } });
        s->addPreset("Folded", "The wave folds over itself.", { { "Fold", 18 }, { "Output", -6 } });
        s->addPreset("Slowed down", "Five semitones down and smeared.", { { "Pitch", -5 }, { "Smear", 0.4f } });
    }

    if (EffectSlot* s = findSlot(all, "Clipper"))
    {
        s->addPreset("Soft clip", "6 dB into a soft clip at -1 dB, 4x.",
            { { "Mode", 1 }, { "Input Gain", 6 }, { "Ceiling", -1 }, { "Oversampling", 2 } });
        s->addPreset("Hard clip", "9 dB into a hard clip at 8x with the second-order antialiasing. Toggle it.",
            { { "Mode", 0 }, { "Input Gain", 9 }, { "Ceiling", -0.5f }, { "Oversampling", 3 }, { "Antialiasing (2nd order)", 1 } });
        s->addPreset("Three stages", "The same total drive spread over three stages.",
            { { "Mode", 3 }, { "Input Gain", 12 }, { "Stages", 3 }, { "Oversampling", 2 } });
        s->addPreset("Short oversampling (audible band)",
            "A soft clip at 4x with a first stage that keeps 20 kHz and stops its image. Switch Oversampling Band to compare.",
            { { "Mode", 1 }, { "Input Gain", 9 }, { "Ceiling", -1 }, { "Oversampling", 2 }, { "Oversampling Band", 1 } });
    }

    // --- Analog models ------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Tape Machine"))
    {
        s->addPreset("15 ips, aligned", "The machine at reference level: clean, with its head bump.", { { "Drive", 0 } });
        s->addPreset("7.5 ips, hot", "Slow tape driven 9 dB: more bump, less top, some flutter and hiss.",
            { { "Speed", 0 }, { "Drive", 9 }, { "Head Bump", 0.7f }, { "Loss", 0.7f }, { "Wow/Flutter", 0.3f }, { "Hiss", -70 } });
        s->addPreset("30 ips, master", "Fast tape: an open top and a steady transport.",
            { { "Speed", 2 }, { "Drive", 4 }, { "Loss", 0.3f }, { "Head Bump", 0.4f }, { "Wow/Flutter", 0.05f } });
        s->addPreset("3.75 ips, vintage tape", "The slowest speed with the vintage formulation.",
            { { "Speed", 3 }, { "Drive", 8 }, { "Loss", 1 }, { "Wow/Flutter", 0.5f }, { "Hiss", -62 }, { "Formulation", 2 } });
        s->addPreset("Under-biased", "Bias at 0.15: brighter and gritty. Compare with Bias at 0.5.", { { "Bias", 0.15f }, { "Drive", 6 } });
        s->addPreset("Over-biased", "Bias at 0.9: darker and smoother.", { { "Bias", 0.9f }, { "Drive", 6 } });
        s->addPreset("Circuit electronics and iron", "The record and play amplifiers as circuits, an output transformer, even harmonics and hum.",
            { { "Electronics", 1 }, { "Output Iron", 0.7f }, { "Even Harmonics", 0.4f }, { "Drive", 6 }, { "Hum", -75 } });
        s->addPreset("Head contour, quarter track", "The low end from the geometry of the head (Head: Contour).",
            { { "Head", 1 }, { "Track", 2 }, { "Speed", 0 }, { "Drive", 4 } });
        s->addPreset("Record emphasis +4 dB", "The top is recorded hotter and played back flat: it saturates first.",
            { { "Record Emphasis", 4 }, { "Drive", 6 } });
        s->addPreset("Speed transport", "The wow and flutter as changes of the tape's speed (Transport: Speed).",
            { { "Transport", 1 }, { "Wow/Flutter", 0.6f }, { "Drive", 4 } });
        s->addPreset("Two-level bias, as it was", "The earlier carrier: it lifts the loud parts before they saturate. Switch Bias Shape to Four Level to compare.",
            { { "Bias Shape", 0 }, { "Drive", 6 } });
        s->addPreset("Four-level bias, over-biased", "Where the lift was largest (bias at 0.9). Switch Bias Shape to Two Level to compare.",
            { { "Bias Shape", 1 }, { "Bias", 0.9f }, { "Drive", 6 } });
        s->addPreset("Channels not quite aligned", "Each channel with its own bias, treble and level, as on a real machine: the image moves a little, a mono sum stays whole. Watch the record peak over the scope.",
            { { "Alignment Tolerance", 1 }, { "Drive", 6 } });
    }

    if (EffectSlot* s = findSlot(all, "Tube Preamp"))
    {
        s->addPreset("Clean and warm", "One stage, 6 dB of drive.", { { "Drive", 6 }, { "Stages", 0 }, { "Sag", 0.2f } });
        s->addPreset("Crunch", "Two stages with a sagging supply.",
            { { "Drive", 18 }, { "Stages", 1 }, { "Sag", 0.5f }, { "Output", -4 } });
        s->addPreset("Lead with a cabinet", "Two stages driven hard into the cabinet. Move Cab Mic Distance.",
            { { "Drive", 28 }, { "Stages", 1 }, { "Treble", 0.6f }, { "Middle", 0.7f }, { "Bass", 0.4f },
              { "Cabinet", 1 }, { "Cab Mic Distance", 0.2f }, { "Output", -8 } });
        s->addPreset("Grid conduction", "The grid draws current when it is driven positive: the note blooms after its attack.",
            { { "Drive", 20 }, { "Stages", 1 }, { "Grid Model", 1 }, { "Output", -4 } });
    }

    if (EffectSlot* s = findSlot(all, "Transformer"))
    {
        s->addPreset("Console iron", "A medium core at 6 dB.", { { "Drive", 6 }, { "Core Size", 0.5f }, { "Resonance", 0.3f } });
        s->addPreset("Small core, driven", "The lows saturate early.", { { "Drive", 14 }, { "Core Size", 0.15f } });
        s->addPreset("Big core, clean", "Headroom in the lows and a soft top.", { { "Drive", 4 }, { "Core Size", 0.9f }, { "Resonance", 0.1f } });
    }

    // --- Pitch and texture --------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Pitch Shifter"))
    {
        s->addPreset("A fifth up", "Seven semitones up.", { { "Semitones", 7 }, { "Quality", 1 } });
        s->addPreset("An octave down", "Twelve semitones down, studio quality.", { { "Semitones", -12 }, { "Quality", 2 } });
        s->addPreset("Voice up, formants kept", "Three semitones up without the small-head effect. Toggle Formant Preserve.",
            { { "Semitones", 3 }, { "Formant Preserve", 1 }, { "Quality", 2 } });
        s->addPreset("Thickener", "A few cents up, half and half with the original.", { { "Semitones", 0.15f }, { "Mix", 0.5f } });
    }

    if (EffectSlot* s = findSlot(all, "Pitch Corrector"))
    {
        s->addPreset("Hard tune, C major", "Instant retune to C major.", { { "Root", 0 }, { "Scale", 1 }, { "Retune Speed", 0 } });
        s->addPreset("Natural, A minor", "A slow retune to A minor with formants kept.",
            { { "Root", 9 }, { "Scale", 2 }, { "Retune Speed", 120 }, { "Formant Preserve", 1 } });
    }

    if (EffectSlot* s = findSlot(all, "Granular"))
    {
        s->addPreset("Cloud", "Many overlapping grains spread across the pair.",
            { { "Grain Size", 120 }, { "Density", 60 }, { "Jitter", 0.6f }, { "Spread", 0.9f }, { "Mix", 0.6f } });
        s->addPreset("Octave shimmer", "Grains an octave up under the original.",
            { { "Pitch", 12 }, { "Grain Size", 90 }, { "Density", 40 }, { "Pitch Jitter", 0.1f }, { "Mix", 0.4f } });
        s->addPreset("Frozen", "The buffer held and scattered.",
            { { "Freeze", 1 }, { "Grain Size", 200 }, { "Density", 80 }, { "Jitter", 1 }, { "Spread", 1 } });
        s->addPreset("Stutter", "A few short grains, in order.", { { "Grain Size", 30 }, { "Density", 8 }, { "Jitter", 0 } });
    }

    // --- Modulation ---------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Chorus"))
    {
        s->addPreset("Lush stereo", "Four voices spread across the pair.",
            { { "Rate", 0.8f }, { "Depth", 6 }, { "Mix", 0.5f }, { "Voices", 4 }, { "Stereo Spread", 1 } });
        s->addPreset("Analog, slow", "The analog model in its slow mode.", { { "Model", 1 }, { "Analog Mode", 0 }, { "Mix", 0.5f } });
        s->addPreset("Analog, fast", "The analog model in its fast mode.", { { "Model", 1 }, { "Analog Mode", 1 }, { "Mix", 0.5f } });
        s->addPreset("Analog, vibrato", "The analog model with no dry signal.", { { "Model", 1 }, { "Analog Mode", 2 }, { "Mix", 1 } });
        s->addPreset("Flanger", "A short delay with a lot of feedback.",
            { { "Centre Delay", 2 }, { "Depth", 1.5f }, { "Rate", 0.3f }, { "Feedback", 0.8f }, { "Mix", 0.5f }, { "Voices", 1 } });
        s->addPreset("Doubler", "A slow, shallow second voice 18 ms behind.",
            { { "Rate", 0.4f }, { "Depth", 2 }, { "Mix", 0.3f }, { "Voices", 2 }, { "Centre Delay", 18 } });
        s->addPreset("Analog, circuit filters", "The analog model with the filter pair of a chorus circuit: darker, more of the clock through. Toggle Circuit Filters.",
            { { "Model", 1 }, { "Analog Mode", 0 }, { "Mix", 0.5f }, { "Circuit Filters", 1 } });
        s->addPreset("Analog, taps in phase", "Both taps moving together (0 degrees): the two lines move together and the chorus narrows to the middle. Move Analog Tap Phase.",
            { { "Model", 1 }, { "Analog Mode", 0 }, { "Mix", 0.5f }, { "Analog Tap Phase", 0 } });
        s->addPreset("Analog, darker tone", "The corner after the lines an octave lower.",
            { { "Model", 1 }, { "Analog Mode", 1 }, { "Mix", 0.5f }, { "Analog Tone", -1 } });
        s->addPreset("Hardware blend", "The mix rule of the hardware: at half, the dry whole plus the wet whole. Compare Mix Rule at Linear.",
            { { "Model", 1 }, { "Analog Mode", 0 }, { "Mix", 0.5f }, { "Mix Rule", 2 } });
    }

    if (EffectSlot* s = findSlot(all, "Mod Filter"))
    {
        s->addPreset("Step sequence", "Eight steps at 8 a second walking the corner around 600 Hz, gliding a little into each.",
            { { "Source", 0 }, { "Cutoff", 600 }, { "Depth", 2.5f }, { "Q", 4 }, { "Step Rate", 8 }, { "Steps", 8 }, { "Glide", 0.15f } });
        s->addPreset("Random steps, swung", "Each cycle draws new values; the steps swing.",
            { { "Source", 0 }, { "Cutoff", 800 }, { "Depth", 3 }, { "Q", 5 }, { "Step Rate", 6 }, { "Steps", 16 }, { "Random Steps", 1 }, { "Swing", 0.5f } });
        s->addPreset("Envelope wah", "A band-pass that opens on every note the audio plays and falls back.",
            { { "Source", 1 }, { "Mode", 1 }, { "Cutoff", 300 }, { "Depth", 4 }, { "Q", 5 }, { "Threshold", -30 }, { "Attack", 5 },
              { "Decay", 250 }, { "Sustain", 0.2f }, { "Release", 150 } });
        s->addPreset("Slow swell", "The envelope opens slowly and stays open while the note lasts.",
            { { "Source", 1 }, { "Cutoff", 200 }, { "Depth", 5 }, { "Q", 2 }, { "Attack", 250 }, { "Decay", 600 }, { "Sustain", 0.7f },
              { "Release", 800 }, { "Curve", 0.5f } });
    }

    if (EffectSlot* s = findSlot(all, "Phaser"))
    {
        s->addPreset("Four stages", "The classic sweep.", { { "Rate", 0.4f }, { "Depth", 0.8f }, { "Mix", 0.5f }, { "Stages", 4 }, { "Feedback", 0.4f } });
        s->addPreset("Twelve stages, deep", "A slow, resonant sweep, wide.",
            { { "Rate", 0.15f }, { "Mix", 0.5f }, { "Stages", 12 }, { "Feedback", 0.7f }, { "Stereo Spread", 0.5f } });
        s->addPreset("Fast vibe", "Six stages at 5 Hz.", { { "Rate", 5 }, { "Depth", 0.5f }, { "Mix", 0.5f }, { "Stages", 6 } });
    }

    if (EffectSlot* s = findSlot(all, "Tremolo"))
    {
        s->addPreset("Amp tremolo", "A sine at 5 Hz.", { { "Rate", 5 }, { "Depth", 0.6f } });
        s->addPreset("Auto-pan", "The two channels in opposition.", { { "Rate", 1.5f }, { "Depth", 1 }, { "Stereo (auto-pan)", 1 } });
        s->addPreset("Chop", "A square at 8 Hz.", { { "Rate", 8 }, { "Depth", 1 }, { "Shape", 2 } });
    }

    if (EffectSlot* s = findSlot(all, "Vibrato"))
    {
        s->addPreset("Gentle", "A third of a semitone at 5 Hz.", { { "Rate", 5 }, { "Depth", 0.3f } });
        s->addPreset("Wobble", "Deep and slow, with a rate that drifts.",
            { { "Rate", 2 }, { "Depth", 1.2f }, { "Mod Rate", 0.3f }, { "Mod Depth", 0.4f } });
        s->addPreset("Analog", "The analog model.", { { "Model", 1 }, { "Rate", 5.5f }, { "Depth", 0.4f } });
    }

    if (EffectSlot* s = findSlot(all, "Ring Modulator"))
    {
        s->addPreset("Metallic", "A carrier at 800 Hz, 60 % wet.", { { "Frequency", 800 }, { "Mix", 0.6f } });
        s->addPreset("Robot", "A low carrier, all wet.", { { "Frequency", 60 }, { "Mix", 1 } });
        s->addPreset("Geometric mean", "The other mode of the modulator.", { { "Frequency", 300 }, { "Mix", 1 }, { "Mode", 1 }, { "Soar", 0.05f } });
    }

    if (EffectSlot* s = findSlot(all, "Freq Shifter"))
    {
        s->addPreset("Barber pole", "Two hertz up against the original: an endless slow phase.", { { "Shift", 2 }, { "Mix", 0.5f } });
        s->addPreset("Thirty hertz up", "Every partial moves by the same amount: no longer harmonic.", { { "Shift", 30 }, { "Mix", 1 } });
        s->addPreset("Down, bell-like", "A hundred and twenty hertz down.", { { "Shift", -120 }, { "Mix", 1 } });
    }

    // --- Spatial ------------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Delay"))
    {
        s->addPreset("Slapback", "One short echo.", { { "Time", 110 }, { "Feedback", 0.15f }, { "Mix", 0.35f } });
        s->addPreset("Tape echo", "The tape character: each repeat darker, with wow and flutter.",
            { { "Time", 320 }, { "Feedback", 0.55f }, { "Mix", 0.35f }, { "Character", 1 }, { "Feedback Mode", 1 },
              { "LP Filter", 4500 }, { "Wow & Flutter", 0.6f } });
        s->addPreset("Bucket brigade", "The bucket character: band-limited and grainy.",
            { { "Time", 280 }, { "Feedback", 0.6f }, { "Mix", 0.4f }, { "Character", 2 }, { "LP Filter", 3000 } });
        s->addPreset("Dub", "Long, dark and near to feeding back.",
            { { "Time", 500 }, { "Feedback", 0.75f }, { "LP Filter", 2500 }, { "HP Filter", 250 }, { "Mix", 0.4f }, { "Feedback Mode", 1 } });
        s->addPreset("Clean quarter note at 120", "Half a second, clean.", { { "Time", 500 }, { "Feedback", 0.35f }, { "Mix", 0.3f } });
    }

    if (EffectSlot* s = findSlot(all, "Reverb"))
    {
        s->addPreset("Small room", "A short room, 25 % wet.", { { "Type", 0 }, { "Mix", 0.25f }, { "Decay", 0.5f }, { "Size", 0.2f } });
        s->addPreset("Vocal plate", "A plate with 30 ms of pre-delay and its lows cut.",
            { { "Type", 3 }, { "Mix", 0.3f }, { "Decay", 1.8f }, { "Pre-Delay", 30 }, { "Low Cut (min = off)", 150 } });
        s->addPreset("Large hall", "Almost three seconds.", { { "Type", 1 }, { "Mix", 0.35f }, { "Decay", 2.8f }, { "Size", 0.7f }, { "Pre-Delay", 20 } });
        s->addPreset("Chamber", "A dense chamber.", { { "Type", 2 }, { "Mix", 0.3f }, { "Decay", 1.4f } });
        s->addPreset("Spring", "The spring tank.", { { "Type", 4 }, { "Mix", 0.35f }, { "Decay", 2 } });
        s->addPreset("Plate, its own tank", "A plate through its figure-eight tank, dense from the first milliseconds. Compare Plate Tank off: the same plate on the delay network.",
            { { "Type", 3 }, { "Mix", 0.35f }, { "Decay", 2.5f }, { "Pre-Delay", 15 }, { "Plate Tank", 1 } });
        s->addPreset("Early digital, 12 kHz", "A hall limited to 12 kHz by an elliptic wall, as early digital reverbs were. The decay is the same; compare Band Limit at its maximum (off).",
            { { "Type", 1 }, { "Mix", 0.35f }, { "Decay", 2.4f }, { "Band Limit (max = off)", 12000 } });
        s->addPreset("Hall with two slopes", "The first decibels fall faster than the rest, as in a hall coupled to a smaller room. Compare Double Slope at 0.",
            { { "Type", 1 }, { "Mix", 0.35f }, { "Decay", 3 }, { "Double Slope", 1 } });
        s->addPreset("Wet EQ that keeps the level", "A 6 dB high shelf on the wet signal at 4 kHz, its loudness taken back. Compare Wet EQ Loudness off.",
            { { "Type", 1 }, { "Mix", 0.35f }, { "Decay", 2 }, { "Wet EQ", 5 }, { "Wet EQ Freq", 4000 }, { "Wet EQ Gain", 6 }, { "Wet EQ Loudness", 1 } });
        s->addPreset("Hall in air", "A large hall whose very top dies as the air takes it (Air Absorption at 1): no sizzle left ringing over 10 kHz. Compare Air Absorption at 0.",
            { { "Type", 1 }, { "Mix", 0.35f }, { "Decay", 2.8f }, { "Size", 0.7f }, { "Pre-Delay", 20 }, { "Air Absorption", 1 } });
        s->addPreset("Cathedral", "Six seconds, as large as it goes.", { { "Type", 5 }, { "Mix", 0.4f }, { "Decay", 6 }, { "Size", 1 } });
        s->addPreset("Cathedral in air", "Six seconds with the air of a large nave (Air Absorption at 1.5): the tail darkens as it goes.",
            { { "Type", 5 }, { "Mix", 0.4f }, { "Decay", 6 }, { "Size", 1 }, { "Air Absorption", 1.5f } });
        s->addPreset("Gated", "The tail is cut when it falls under -30 dB.",
            { { "Type", 0 }, { "Mix", 0.45f }, { "Decay", 1.5f }, { "Gate (min = off)", -30 }, { "Gate Hold", 120 }, { "Gate Release", 60 } });
        s->addPreset("Out of the way of the dry", "The tail dips 9 dB while the source sounds (Dip Under Dry).",
            { { "Type", 1 }, { "Mix", 0.4f }, { "Decay", 2.5f }, { "Dip Under Dry", 9 } });
        s->addPreset("Shimmer", "An octave up fed back into the tail.", { { "Type", 1 }, { "Mix", 0.4f }, { "Decay", 4 }, { "Shimmer", 0.5f } });
        s->addPreset("Long below, short on top", "A high shelf of the decay: the top dies in 40 % of the time (Decay Band).",
            { { "Type", 1 }, { "Mix", 0.35f }, { "Decay", 3 }, { "Decay Band", 3 }, { "Decay Band Freq", 3000 }, { "Decay Band Time", 0.4f } });
        s->addPreset("Pre-delay of an eighth at 120", "The pre-delay counted in notes.",
            { { "Type", 3 }, { "Mix", 0.3f }, { "Decay", 1.8f }, { "Tempo", 120 }, { "Pre-Delay Note", 4 } });
        s->addPreset("Hall, eco quality", "The lighter engine. Compare with Quality: Full.",
            { { "Type", 1 }, { "Quality", 1 }, { "Mix", 0.35f }, { "Decay", 2.5f } });
        s->addPreset("Held tail", "Play something, then switch Hold Tail on: the tail stays.",
            { { "Type", 1 }, { "Mix", 0.5f }, { "Decay", 4 } });
    }

    if (EffectSlot* s = findSlot(all, "Convolution Reverb"))
    {
        s->addPreset("30 % wet", "The response as it is.", { { "Mix", 0.3f } });
        s->addPreset("Half the decay", "The same response, dying twice as fast (Decay Scale).", { { "Mix", 0.3f }, { "Decay Scale", 0.5f } });
        s->addPreset("Stretched", "The response played slower: a larger, darker space.", { { "Mix", 0.3f }, { "Stretch", 1.6f } });
        s->addPreset("Gated", "The tail is cut under -35 dB.", { { "Mix", 0.4f }, { "Gate (min = off)", -35 } });
    }

    if (EffectSlot* s = findSlot(all, "Panner"))
    {
        s->addPreset("Hard left", "Equal power, all the way.", { { "Pan", -1 } });
        s->addPreset("Binaural, to the right", "Level and arrival time between the ears.", { { "Pan", 0.5f }, { "Algorithm", 1 } });
        s->addPreset("Haas, to the right", "The same level in both ears, one of them late.", { { "Pan", 0.6f }, { "Algorithm", 4 } });
        s->addPreset("Spectral, to the left", "The far ear loses its top.", { { "Pan", -0.6f }, { "Algorithm", 5 } });
    }

    if (EffectSlot* s = findSlot(all, "Stereo Width"))
    {
        s->addPreset("Wider", "The sides up by half.", { { "Width", 1.5f } });
        s->addPreset("Mono check", "No sides.", { { "Width", 0 } });
        s->addPreset("Wide, bass in the middle", "Wider, with the lows kept mono.", { { "Width", 1.6f }, { "Bass Mono", 1 } });
    }

    // --- Spectral -----------------------------------------------------------------

    if (EffectSlot* s = findSlot(all, "Denoiser"))
    {
        s->addPreset("Gentle, 12 dB", "Switch Learn Noise on over a passage of noise alone, then off.",
            { { "Reduction", 12 }, { "Detail", 12 }, { "Gain Release", 80 } });
        s->addPreset("Strong, 30 dB", "A deeper reduction read in bands of a sixth, for a steadier residual.",
            { { "Reduction", 30 }, { "Threshold", 3 }, { "Detail", 6 }, { "Gain Release", 150 } });
        s->addPreset("Finest, each bin", "Detail at the top: down to the space between the partials. Turn it left to compare.",
            { { "Reduction", 18 }, { "Detail", 96 } });
        s->addPreset("The detail wide open", "The noise read by the octave: what plays keeps the noise around it.",
            { { "Reduction", 18 }, { "Detail", 1 } });
        s->addPreset("Shorter pre-echo", "Short frames only around attacks: what is spread ahead of them stays within 5 ms.",
            { { "Reduction", 18 }, { "Filter Mode (5 ms at attacks)", 1 }, { "Detail", 96 } });
    }

    if (EffectSlot* s = findSlot(all, "Tonal Balance"))
    {
        s->addPreset("Gentle", "Half way to an even balance, 6 dB at most.", { { "Balance", 0.5f }, { "Range", 6 } });
        s->addPreset("Fill more than cut", "The balance lifts what is lacking more than it lowers what is in excess, and the bias counts more of the programme as lacking: holes are filled, humps barely touched. Move Balance Bias from -4 to +4 dB.",
            { { "Balance", 1 }, { "Range", 12 }, { "Balance Asymmetry", 0.6f }, { "Balance Bias", 2 } });
        s->addPreset("Strong", "All the way, 12 dB at most, with the level kept.",
            { { "Balance", 1 }, { "Range", 12 }, { "Fill Dips", 0.6f }, { "Trim Peaks", 0.8f }, { "Level Compensation", 1 } });
        s->addPreset("Only tame what sticks out", "No filling of dips.", { { "Balance", 0.8f }, { "Fill Dips", 0 }, { "Trim Peaks", 1 } });
        s->addPreset("Even power as the reference", "The reference is a programme with the same power in every band.",
            { { "Balance", 0.8f }, { "Reference", 1 } });
        s->addPreset("Towards a brighter balance", "The target leans 1.5 dB per octave to the top.", { { "Balance", 0.6f }, { "Tilt", 1.5f } });
        s->addPreset("Low end in detail", "Dips and peaks at full with a small knee: the curve follows the lumps and the holes of the low end. Turn Detail left for the broad shape.",
            { { "Balance", 0.5f }, { "Fill Dips", 1 }, { "Trim Peaks", 1 }, { "Contrast Knee", 1 }, { "Range", 9 }, { "Low Freq", 20 }, { "Detail", 12 } });
        s->addPreset("Only the detail", "No broad balance: only what stands out of its two sides is trimmed and what falls under them filled. Move Detail.",
            { { "Balance", 0 }, { "Fill Dips", 0.8f }, { "Trim Peaks", 0.8f }, { "Range", 9 }, { "Low Freq", 20 }, { "Detail", 6 } });
        s->addPreset("Finest detail", "A 24th of an octave: single partials are trimmed and the space between them is left alone.",
            { { "Balance", 0.5f }, { "Fill Dips", 0.8f }, { "Trim Peaks", 0.8f }, { "Low Freq", 20 }, { "Detail", 24 } });
        s->addPreset("The detail wide open", "The same amounts an octave wide: one broad shape.",
            { { "Balance", 0.5f }, { "Fill Dips", 0.8f }, { "Trim Peaks", 0.8f }, { "Low Freq", 20 }, { "Detail", 1 } });
        s->addPreset("One curve for all, time focus", "A common response instead of one per band, and a shorter window at the top.",
            { { "Balance", 0.8f }, { "Response", 1 }, { "Time Focus", 1 } });
    }

    if (EffectSlot* s = findSlot(all, "Resonance Suppressor"))
    {
        s->addPreset("Polish", "A light hand: 6 dB at most.", { { "Strength", 0.6f }, { "Range", 6 } });
        s->addPreset("Harsh voice", "A lower threshold and more range. Hear Removed plays what it takes.",
            { { "Threshold", 3 }, { "Range", 15 }, { "Width", 0.25f } });
        s->addPreset("Surgical", "The finest detail: narrow cuts, down into the low end (which then follows later).",
            { { "Detail", 24 }, { "Range", 15 }, { "Threshold", 4 } });
        s->addPreset("Broad", "The detail wide open: only what is wide is found, and the cuts are wide.",
            { { "Detail", 2 }, { "Threshold", 3 } });
        s->addPreset("Deep mode", "More detail and stronger: cuts up to half as wide and half as deep again, less under 150 Hz.", { { "Mode", 1 } });
        s->addPreset("Boomy low end", "The sub guard open: a lone low line (hum, boom) is cut like any other.", { { "Sub Guard", 0 } });
        s->addPreset("Knee and slow to act", "A soft threshold, and only what lasts 150 ms is treated.",
            { { "Knee", 6 }, { "Persistence", 150 } });
        s->addPreset("Quiet passages left alone", "Under -50 dBFS it does less and less (Quiet Level).",
            { { "Quiet Level", -50 } });
        s->addPreset("By ear weighting", "The detection weighted as the ear hears.", { { "Ear Weighting", 1 } });
        s->addPreset("Middle and sides", "The pair treated as its middle and its sides.", { { "Stereo", 1 }, { "Link", 0.5f } });
        s->addPreset("Short ring", "Short kernels at the top: a cut there rings for less time after the event, as deep.",
            { { "Threshold", 3 }, { "Short Kernel", 1 } });
    }

    if (EffectSlot* s = findSlot(all, "Spectral Dynamic EQ"))
    {
        s->addPreset("De-harsh at 3 kHz", "A bell that only takes down the partials that stick out.",
            { { "B1 Shape", 1 }, { "B1 Freq", 3000 }, { "B1 Q", 1.5f }, { "B1 Threshold", -30 }, { "B1 Ratio", 4 }, { "B1 Range", -12 } });
        s->addPreset("Air under control", "A high shelf from 8 kHz.",
            { { "B2 Shape", 3 }, { "B2 Freq", 8000 }, { "B2 Threshold", -35 }, { "B2 Ratio", 3 }, { "B2 Range", -9 } });
        s->addPreset("Both bands, finest detail", "The two bands moving a 24th of an octave fine.",
            { { "B1 Shape", 1 }, { "B1 Freq", 3000 }, { "B1 Q", 1.5f }, { "B1 Threshold", -30 }, { "B1 Ratio", 4 }, { "B1 Range", -12 },
              { "B2 Shape", 3 }, { "B2 Freq", 8000 }, { "B2 Threshold", -35 }, { "B2 Ratio", 3 }, { "B2 Range", -9 }, { "Detail", 24 } });
        s->addPreset("Both bands, time focus", "The two bands with a shorter window at the top, read where it is played.",
            { { "B1 Shape", 1 }, { "B1 Freq", 3000 }, { "B1 Q", 1.5f }, { "B1 Threshold", -30 }, { "B1 Ratio", 4 }, { "B1 Range", -12 },
              { "B2 Shape", 3 }, { "B2 Freq", 8000 }, { "B2 Threshold", -35 }, { "B2 Ratio", 3 }, { "B2 Range", -9 }, { "Time Focus", 1 } });
        s->addPreset("Low end, line by line", "A wide bell over the bass that takes the notes that jump out, one by one.",
            { { "B1 Shape", 1 }, { "B1 Freq", 90 }, { "B1 Q", 0.5f }, { "B1 Threshold", -14 }, { "B1 Ratio", 6 }, { "B1 Range", -9 }, { "Detail", 12 } });
        s->addPreset("The detail wide open", "The same bell moving as one broad shape.",
            { { "B1 Shape", 1 }, { "B1 Freq", 3000 }, { "B1 Q", 0.7f }, { "B1 Threshold", -20 }, { "B1 Ratio", 4 }, { "B1 Range", -12 }, { "Detail", 1 } });
        s->addPreset("Presence lifted", "A bell at 4 kHz that raises what passes the threshold.",
            { { "B1 Shape", 1 }, { "B1 Freq", 4000 }, { "B1 Q", 1 }, { "B1 Threshold", -40 }, { "B1 Ratio", 2 }, { "B1 Range", 6 } });
    }
}

} // namespace dsplab
