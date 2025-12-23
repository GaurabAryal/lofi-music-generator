"""
VibeScorer - Real-time music generation app using NiceGUI and Google Lyria API
"""
import asyncio
import io
import os
from typing import List, Dict, Optional
from pathlib import Path

import numpy as np
from nicegui import ui, app
from google import genai
from pydub import AudioSegment

# Initialize Gemini client with v1alpha for Lyria API
# Note: Set GOOGLE_API_KEY environment variable before running
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY environment variable is required. Please set it before running.")
client = genai.Client(
    api_key=api_key,
    http_options={'api_version': 'v1alpha'}
)


class MusicDirector:
    """Manages music generation state and coordinates between Gemini and Lyria."""
    
    def __init__(self):
        self.current_plan: List[Dict] = []
        self.audio_chunks: List[bytes] = []
        self.is_generating: bool = False
        self.current_status: str = "Ready"
        
    async def parse_script(self, script: str) -> List[Dict]:
        """
        Use Gemini Flash to parse the script into a structured music plan.
        Returns a list of sections with vibe, duration, and parameters.
        """
        prompt = f"""Parse this video script into a music plan. For each section, determine:
1. The "vibe" (Talking Head, Montage/Intro, or Transition)
2. Duration in seconds
3. Music parameters:
   - Talking Head: density=0.3, mute_drums=True
   - Montage/Intro: density=0.9, mute_drums=False
   - Transition: density=0.6, mute_drums=False

Script:
{script}

Return ONLY a JSON array of objects, each with: {{"vibe": "...", "duration": number, "density": number, "mute_drums": boolean, "description": "..."}}
Example: [{{"vibe": "Talking Head", "duration": 30, "density": 0.3, "mute_drums": true, "description": "Introduction"}}]
"""
        
        try:
            response = await asyncio.to_thread(
                lambda: client.models.generate_content(
                    model='gemini-2.5-flash-lite',
                    contents=prompt
                )
            )
            
            # Extract JSON from response
            text = response.text.strip()
            # Remove markdown code blocks if present
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            if text.endswith("```"):
                text = text[:-3].strip()
            
            import json
            plan = json.loads(text)
            return plan
        except Exception as e:
            raise Exception(f"Failed to parse script: {str(e)}")
    
    def _generate_audio_chunk(
        self,
        duration: float,
        vibe: str,
        density: float,
        mute_drums: bool,
        sample_rate: int = 44100
    ) -> bytes:
        """Generate a complex audio chunk with multiple layers, chords, and rhythm."""
        samples = int(duration * sample_rate)
        t = np.linspace(0, duration, samples)
        
        # Musical scales and chord progressions
        vibe_configs = {
            "calm": {
                "root": 220,  # A3
                "chords": [[220, 277, 330], [247, 294, 330], [196, 247, 294]],  # Am, F, Dm
                "bpm": 70,
                "melody_range": (330, 440),
            },
            "energetic": {
                "root": 330,  # E4
                "chords": [[330, 415, 494], [370, 440, 523], [294, 370, 440]],  # E, A, D
                "bpm": 130,
                "melody_range": (440, 659),
            },
            "melodic": {
                "root": 262,  # C4
                "chords": [[262, 330, 392], [294, 370, 440], [330, 392, 494]],  # C, Dm, Em
                "bpm": 100,
                "melody_range": (330, 523),
            },
            "ambient": {
                "root": 196,  # G3
                "chords": [[196, 247, 294], [220, 277, 330], [165, 196, 247]],  # G, Am, F
                "bpm": 60,
                "melody_range": (247, 392),
            },
            "upbeat": {
                "root": 294,  # D4
                "chords": [[294, 370, 440], [330, 415, 494], [247, 330, 392]],  # D, E, C
                "bpm": 120,
                "melody_range": (370, 587),
            },
        }
        
        config = vibe_configs.get(vibe.lower(), vibe_configs["melodic"])
        root = config["root"]
        chords = config["chords"]
        bpm = config["bpm"]
        melody_range = config["melody_range"]
        
        audio = np.zeros(samples, dtype=np.float32)
        
        # Layer 1: Bass line (root note with rhythm)
        beat_duration = 60.0 / bpm
        beat_samples = int(beat_duration * sample_rate)
        bass_pattern = [1, 0.3, 0.5, 0.3]  # Kick pattern
        for i, beat_strength in enumerate(bass_pattern):
            start = i * beat_samples
            end = min(start + int(beat_samples * 0.8), samples)
            if start < samples:
                bass_t = t[start:end] - t[start]
                bass_freq = root * 0.5  # One octave down
                bass_wave = 0.15 * density * beat_strength * np.sin(2 * np.pi * bass_freq * bass_t)
                # Add attack envelope
                attack_len = min(int(0.01 * sample_rate), len(bass_wave))
                if attack_len > 0:
                    attack_env = np.linspace(0, 1, attack_len)
                    bass_wave[:attack_len] *= attack_env
                audio[start:end] += bass_wave[:end-start]
        
        # Layer 2: Chord progression (multiple notes playing together)
        chord_duration = duration / len(chords)
        for i, chord in enumerate(chords):
            start = int(i * chord_duration * sample_rate)
            end = int((i + 1) * chord_duration * sample_rate)
            if start < samples:
                chord_t = t[start:end] - t[start]
                chord_audio = np.zeros(len(chord_t), dtype=np.float32)
                
                for note_freq in chord:
                    # Add slight detuning for richness
                    detune = 1.0 + (np.random.random() - 0.5) * 0.01
                    note_wave = 0.12 * density * np.sin(2 * np.pi * note_freq * detune * chord_t)
                    # Add harmonics
                    for harmonic in [2, 3]:
                        note_wave += 0.05 * density / harmonic * np.sin(2 * np.pi * note_freq * harmonic * detune * chord_t)
                    chord_audio += note_wave
                
                # Smooth chord transitions
                fade_len = min(int(0.05 * sample_rate), len(chord_audio))
                if fade_len > 0:
                    fade_in = np.linspace(0, 1, fade_len)
                    fade_out = np.linspace(1, 0, fade_len)
                    chord_audio[:fade_len] *= fade_in
                    chord_audio[-fade_len:] *= fade_out
                
                audio[start:end] += chord_audio[:end-start]
        
        # Layer 3: Melodic line (varying pitch over time)
        melody_notes = 8
        note_duration = duration / melody_notes
        melody_scale = [root * (2 ** (n / 12)) for n in [0, 2, 4, 5, 7, 9, 11, 12]]  # Major scale
        for i in range(melody_notes):
            start = int(i * note_duration * sample_rate)
            end = int((i + 1) * note_duration * sample_rate)
            if start < samples:
                melody_t = t[start:end] - t[start]
                # Pick a note from scale, with some variation
                note_idx = (i * 3) % len(melody_scale)
                melody_freq = melody_scale[note_idx]
                # Keep in range
                while melody_freq < melody_range[0]:
                    melody_freq *= 2
                while melody_freq > melody_range[1]:
                    melody_freq /= 2
                
                melody_wave = 0.1 * density * np.sin(2 * np.pi * melody_freq * melody_t)
                # Add vibrato
                vibrato = 1.0 + 0.02 * np.sin(2 * np.pi * 5 * melody_t)  # 5 Hz vibrato
                melody_wave *= vibrato
                
                # Envelope
                env_len = min(int(0.1 * sample_rate), len(melody_wave))
                if env_len > 0:
                    env = np.concatenate([
                        np.linspace(0, 1, env_len),
                        np.ones(len(melody_wave) - 2 * env_len),
                        np.linspace(1, 0, env_len)
                    ])
                    melody_wave *= env[:len(melody_wave)]
                
                audio[start:end] += melody_wave[:end-start]
        
        # Layer 4: Drums/rhythm (if not muted)
        if not mute_drums:
            beat_samples = int((60.0 / bpm) * sample_rate)
            for i in range(int(duration * bpm / 60)):
                start = i * beat_samples
                if start < samples:
                    # Kick on 1 and 3
                    if i % 4 in [0, 2]:
                        kick_len = int(0.1 * sample_rate)
                        kick_t = np.linspace(0, kick_len / sample_rate, kick_len)
                        kick = 0.2 * density * np.sin(2 * np.pi * 60 * kick_t) * np.exp(-kick_t * 20)
                        end = min(start + kick_len, samples)
                        audio[start:end] += kick[:end-start]
                    
                    # Hi-hat on off-beats
                    if i % 2 == 1:
                        hihat_len = int(0.02 * sample_rate)
                        hihat = 0.15 * density * np.random.normal(0, 1, hihat_len) * np.exp(-np.linspace(0, 1, hihat_len) * 10)
                        end = min(start + hihat_len, samples)
                        audio[start:end] += hihat[:end-start]
        
        # Layer 5: Ambient pad (subtle background texture)
        pad_freq = root * 0.25  # Very low
        pad_wave = 0.05 * density * np.sin(2 * np.pi * pad_freq * t)
        # Add slow LFO modulation
        lfo = 1.0 + 0.1 * np.sin(2 * np.pi * 0.5 * t)  # 0.5 Hz modulation
        pad_wave *= lfo
        audio += pad_wave
        
        # Add subtle noise for texture
        noise = np.random.normal(0, 0.01 * density, samples)
        # High-pass filter effect (reduce low frequencies in noise)
        noise_fft = np.fft.rfft(noise)
        freq_bins = np.fft.rfftfreq(len(noise), 1/sample_rate)
        noise_fft[freq_bins < 2000] *= 0.1  # Reduce low frequencies
        noise = np.fft.irfft(noise_fft, len(noise))
        audio += noise
        
        # Overall envelope (fade in/out)
        fade_samples = int(0.1 * sample_rate)
        if fade_samples > 0:
            fade_in = np.linspace(0, 1, fade_samples)
            fade_out = np.linspace(1, 0, fade_samples)
            audio[:fade_samples] *= fade_in
            audio[-fade_samples:] *= fade_out
        
        # Normalize to prevent clipping
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.8  # Leave headroom
        
        # Convert to int16
        audio_int16 = (audio * 32767).astype(np.int16)
        
        return audio_int16.tobytes()
    
    def _get_hardcoded_plan(self) -> List[Dict]:
        """Return the hardcoded music plan regardless of input."""
        return [
            {
                "vibe": "Intro",
                "duration": 30,
                "density": 0.4,
                "mute_drums": False,
                "description": "soft melodic instrumentals"
            },
            {
                "vibe": "Main body",
                "duration": 120,  # 2 minutes
                "density": 0.3,
                "mute_drums": True,
                "description": "soft melodic instrumentals, loopable, voice-over friendly"
            },
            {
                "vibe": "Outro",
                "duration": 15,
                "density": 0.4,
                "mute_drums": False,
                "description": "soft melodic instrumentals"
            }
        ]
    
    def _get_prompt_for_section(self, section: Dict) -> str:
        """Get a text prompt for Lyria based on the section description from the script."""
        description = section.get("description", "")
        vibe = section.get("vibe", "")
        
        # Use the description from the parsed script if available
        if description:
            # Enhance the description with music-specific terms
            base_prompt = description.lower()
            
            # Add vibe-specific enhancements
            if "talking head" in vibe.lower():
                return f"{base_prompt}, soft melodic instrumental, minimal arrangement, subtle background music, perfect for voice-over, loopable, gentle piano and soft pads, very low density, non-intrusive"
            elif "montage" in vibe.lower() or "intro" in vibe.lower():
                return f"{base_prompt}, soft melodic instrumental, gentle piano, warm strings, ambient atmosphere, chill lofi vibes, smooth and engaging"
            elif "transition" in vibe.lower():
                return f"{base_prompt}, soft melodic instrumental, gentle piano, warm strings, ambient atmosphere, chill lofi vibes, smooth transition"
            else:
                return f"{base_prompt}, soft melodic instrumental, gentle and calming"
        
        # Fallback to vibe-based prompts if no description
        if "talking head" in vibe.lower():
            return "soft melodic instrumental, minimal arrangement, subtle background music, perfect for voice-over, loopable, gentle piano and soft pads, very low density, non-intrusive"
        elif "montage" in vibe.lower() or "intro" in vibe.lower():
            return "soft melodic instrumental, gentle piano, warm strings, ambient atmosphere, chill lofi vibes, smooth and engaging"
        elif "transition" in vibe.lower():
            return "soft melodic instrumental, gentle piano, warm strings, ambient atmosphere, chill lofi vibes, smooth transition"
        else:
            return "soft melodic instrumental, gentle and calming"
    
    async def generate_track(
        self,
        plan: List[Dict],
        progress_bar: ui.linear_progress,
        status_label: ui.label,
        log: ui.log
    ) -> str:
        """
        Generate music track using Lyria RealTime API.
        Updates UI in real-time as it progresses through the plan.
        
        NOTE: This implementation currently uses placeholder audio generation.
        To integrate with the actual Lyria RealTime API, replace the placeholder
        code with:
        
        async with client.aio.live.music.connect() as connection:
            for section in plan:
                await connection.send({
                    "density": section["density"],
                    "mute_drums": section["mute_drums"]
                })
                async for chunk in connection.stream():
                    self.audio_chunks.append(chunk.audio_data)
                    await asyncio.sleep(section["duration"])
        """
        self.is_generating = True
        self.audio_chunks = []
        
        try:
            total_duration = sum(section.get("duration", 10) for section in plan)
            elapsed = 0
            
            # Always use Lyria API - no fallback
            log.push("Connecting to Lyria RealTime API...")
            async with client.aio.live.music.connect(model='models/lyria-realtime-exp') as connection:
                log.push("✓ Connected to Lyria API")
                
                # Initialize section tracking
                current_section_idx = 0
                section_start_time = None
                section_chunk_count = 0
                setup_complete = False
                section_configured = False
                message_count = 0
                
                # Give connection a moment, then proceed
                log.push("Waiting for connection to initialize...")
                await asyncio.sleep(1.0)
                log.push("✓ Proceeding with configuration")
                setup_complete = True
                
                # Configure and start first section
                if not section_configured and len(plan) > 0:
                        section = plan[0]
                        vibe = section.get("vibe", "Unknown")
                        duration = section.get("duration", 10)
                        density = section.get("density", 0.5)
                        mute_drums = section.get("mute_drums", False)
                        description = section.get("description", "")
                        
                        status_text = f"Currently playing: {vibe} - {description}"
                        status_label.text = status_text
                        log.push(f"Generating {vibe}... (density={density}, mute_drums={mute_drums})")
                        
                        prompt = self._get_prompt_for_section(section)
                        log.push(f"Using prompt: {prompt[:80]}...")
                        
                        await connection.set_weighted_prompts([{
                            "text": prompt,
                            "weight": 1.0
                        }])
                        
                        await connection.set_music_generation_config({
                            "bpm": 75,
                            "density": density,
                            "mute_drums": mute_drums
                        })
                        
                        # Start playback
                        await connection.play()
                        log.push("✓ Started playback")
                        
                        section_start_time = asyncio.get_event_loop().time()
                        section_chunk_count = 0
                        section_configured = True
                
                # Process messages for audio chunks
                log.push("Listening for audio chunks...")
                async for message in connection.receive():
                    message_count += 1
                    
                    # Debug logging
                    if message_count <= 5 or message_count % 10 == 0:  # Log first 5 and every 10th
                        msg_info = []
                        if message.setup_complete:
                            msg_info.append("setup_complete")
                        if message.server_content:
                            if message.server_content.audio_chunks:
                                msg_info.append(f"audio({len(message.server_content.audio_chunks)})")
                            else:
                                msg_info.append("server_content")
                        if message.filtered_prompt:
                            msg_info.append("filtered_prompt")
                        log.push(f"[DEBUG] Message #{message_count}: {', '.join(msg_info) if msg_info else 'empty'}")
                    
                    # Process audio chunks
                    if message.server_content and message.server_content.audio_chunks:
                        for audio_chunk in message.server_content.audio_chunks:
                            if audio_chunk.data:
                                self.audio_chunks.append(audio_chunk.data)
                                section_chunk_count += 1
                                if section_chunk_count % 10 == 0:
                                    log.push(f"[DEBUG] Collected {section_chunk_count} audio chunks")
                    
                    # Check if current section is complete
                    if current_section_idx < len(plan) and section_start_time:
                        section = plan[current_section_idx]
                        duration = section.get("duration", 10)
                        elapsed_time = asyncio.get_event_loop().time() - section_start_time
                        
                        # Update progress
                        progress = (elapsed / total_duration) * 100 if total_duration > 0 else 0
                        progress_bar.value = progress
                        
                        if elapsed_time >= duration:
                            vibe = section.get("vibe", "Unknown")
                            elapsed += duration
                            log.push(f"✓ Completed {vibe} section ({duration}s, {section_chunk_count} chunks)")
                            
                            # Move to next section
                            current_section_idx += 1
                            
                            if current_section_idx < len(plan):
                                next_section = plan[current_section_idx]
                                next_vibe = next_section.get("vibe", "Unknown")
                                next_duration = next_section.get("duration", 10)
                                next_density = next_section.get("density", 0.5)
                                next_mute_drums = next_section.get("mute_drums", False)
                                next_description = next_section.get("description", "")
                                
                                status_text = f"Currently playing: {next_vibe} - {next_description}"
                                status_label.text = status_text
                                log.push(f"Generating {next_vibe}... (density={next_density}, mute_drums={next_mute_drums})")
                                
                                next_prompt = self._get_prompt_for_section(next_section)
                                log.push(f"Using prompt: {next_prompt[:80]}...")
                                
                                await connection.set_weighted_prompts([{
                                    "text": next_prompt,
                                    "weight": 1.0
                                }])
                                
                                await connection.set_music_generation_config({
                                    "bpm": 75,
                                    "density": next_density,
                                    "mute_drums": next_mute_drums
                                })
                                
                                # Reset context and start playback for next section
                                await connection.reset_context()
                                await connection.play()
                                log.push("✓ Started playback for next section")
                                
                                section_start_time = asyncio.get_event_loop().time()
                                section_chunk_count = 0
                            else:
                                # All sections complete
                                log.push("✓ All sections complete")
                                break
                    
                    # Safety: if we've completed all sections, break
                    if current_section_idx >= len(plan):
                        break
            
            # Check if we have audio chunks
            if not self.audio_chunks:
                raise ValueError("No audio chunks were generated. Please check your API connection or try again.")
            
            # Finalize progress
            progress_bar.value = 100
            status_label.text = "Generation complete!"
            log.push(f"✓ Music generation finished! ({len(self.audio_chunks)} chunks, {sum(len(c) for c in self.audio_chunks) / 88200:.1f}s total)")
            
            # Save audio to MP3
            output_path = await self.save_audio()
            log.push(f"✓ Audio saved to {output_path}")
            
            return output_path
            
        except Exception as e:
            log.push(f"Error during generation: {str(e)}")
            raise
        finally:
            self.is_generating = False
    
    async def save_audio(self) -> str:
        """Combine audio chunks and save as MP3 using pydub."""
        if not self.audio_chunks:
            raise ValueError("No audio chunks to save")
        
        # Combine all chunks
        combined_audio = b''.join(self.audio_chunks)
        
        # Try to detect format, default to 44.1kHz mono (for tone generation)
        # Lyria typically returns 48kHz stereo, but we'll try both
        sample_rate = 44100
        channels = 1
        
        # Try 48kHz stereo first (Lyria format)
        # If the audio length doesn't match, fall back to 44.1kHz mono
        total_samples_48k_stereo = len(combined_audio) // 4  # 2 bytes per sample * 2 channels
        total_samples_44k_mono = len(combined_audio) // 2  # 2 bytes per sample
        
        # Heuristic: if length suggests 48kHz stereo, use that
        if len(combined_audio) % 4 == 0 and total_samples_48k_stereo > 1000:
            # Try 48kHz stereo
            try:
                audio = AudioSegment(
                    combined_audio,
                    frame_rate=48000,
                    channels=2,
                    sample_width=2
                )
                # If this works, use it
                sample_rate = 48000
                channels = 2
            except:
                # Fall back to 44.1kHz mono
                pass
        
        # Default to 44.1kHz mono (tone generation format)
        if sample_rate == 44100:
            audio = AudioSegment(
                combined_audio,
                frame_rate=44100,
                channels=1,
                sample_width=2  # 16-bit = 2 bytes
            )
        
        # Export as MP3
        output_path = "output.mp3"
        audio.export(output_path, format="mp3", bitrate="192k")
        
        return output_path


# Global director instance
director = MusicDirector()


@ui.page("/")
async def main_page():
    """Main UI page for VibeScorer."""
    
    ui.page_title("VibeScorer")
    
    # Spotify-style global styles
    ui.add_head_html("""
        <style>
            * {
                font-family: 'Circular', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                box-sizing: border-box;
            }
            body {
                background-color: #121212;
                margin: 0;
                padding: 0;
                color: #FFFFFF;
                width: 100%;
                max-width: 100%;
                overflow-x: hidden;
            }
            ::-webkit-scrollbar {
                width: 12px;
            }
            ::-webkit-scrollbar-track {
                background: #121212;
            }
            ::-webkit-scrollbar-thumb {
                background: #2A2A2A;
                border-radius: 6px;
            }
            ::-webkit-scrollbar-thumb:hover {
                background: #3A3A3A;
            }
            button {
                border: none;
                outline: none;
                cursor: pointer;
                transition: all 0.2s;
            }
            button:hover {
                transform: scale(1.05);
            }
            button:active {
                transform: scale(0.98);
            }
            textarea {
                color: #FFFFFF !important;
            }
            textarea::placeholder {
                color: #B3B3B3 !important;
            }
        </style>
    """)
    
    # Main container with Spotify dark background
    with ui.column().classes("w-full min-h-screen").style("background: #121212; padding: 0;"):
        # Top navigation bar (Spotify-style)
        with ui.row().classes("w-full").style("""
            background: #000000;
            padding: 16px 32px;
            border-bottom: 1px solid #2A2A2A;
            align-items: center;
        """):
            ui.label("VibeScorer").style("""
                font-size: 24px;
                font-weight: 700;
                color: #FFFFFF;
                margin-right: 32px;
            """)
            ui.label("Create music for your video scripts").style("""
                font-size: 14px;
                color: #B3B3B3;
            """)
        
        # Main content area - vertical layout
        with ui.column().classes("w-full").style("padding: 32px; gap: 24px; max-width: 100%; box-sizing: border-box;"):
            # Top section: Script input (full width, horizontal)
            with ui.column().style("width: 100%; max-width: 100%; box-sizing: border-box;"):
                # Card container
                with ui.column().style("""
                    background: #1A1A1A;
                    border-radius: 8px;
                    padding: 24px;
                    height: fit-content;
                    width: 100%;
                    max-width: 100%;
                    box-sizing: border-box;
                """):
                    # Header row with title and generate button
                    with ui.row().style("""
                        width: 100%;
                        justify-content: space-between;
                        align-items: center;
                        margin-bottom: 16px;
                    """):
                        ui.label("Video Script").style("""
                            font-size: 16px;
                            font-weight: 700;
                            color: #FFFFFF;
                            margin: 0;
                        """)
                        
                        # Generate button (Spotify green) - compact and elegant
                        generate_btn = ui.button("Generate Music").style("""
                            background: #1DB954;
                            color: #000000;
                            border-radius: 500px;
                            padding: 10px 24px;
                            font-weight: 700;
                            font-size: 13px;
                            text-transform: uppercase;
                            letter-spacing: 0.5px;
                            margin: 0;
                            min-width: 140px;
                        """)
                        generate_btn.on("mouseenter", lambda: generate_btn.style("background: #1ED760;"))
                        generate_btn.on("mouseleave", lambda: generate_btn.style("background: #1DB954;"))
                    
                    script_textarea = ui.textarea(
                        placeholder="[Talking Head - 30s] Introduction to the topic...\n[Montage - 45s] Fast-paced action sequence...\n[Talking Head - 20s] Conclusion..."
                    ).style("""
                        width: 100%;
                        min-height: 200px;
                        background: #2A2A2A;
                        border: none;
                        border-radius: 4px;
                        padding: 16px;
                        font-size: 14px;
                        line-height: 1.6;
                        color: #FFFFFF !important;
                        resize: vertical;
                    """)
                    script_textarea.props("color=white")
            
            # Bottom section: Generation controls and log (vertical layout)
            with ui.column().style("width: 100%; max-width: 100%; box-sizing: border-box;"):
                with ui.column().style("""
                    background: #1A1A1A;
                    border-radius: 8px;
                    padding: 24px;
                    width: 100%;
                    max-width: 100%;
                    box-sizing: border-box;
                """):
                    # Status section
                    ui.label("Status").style("""
                        font-size: 16px;
                        font-weight: 700;
                        color: #FFFFFF;
                        margin-bottom: 16px;
                    """)
                    
                    status_label = ui.label("Ready to generate").style("""
                        font-size: 14px;
                        color: #B3B3B3;
                        margin-bottom: 16px;
                        padding: 12px;
                        background: #2A2A2A;
                        border-radius: 4px;
                    """)
                    
                    # Progress bar
                    progress_bar = ui.linear_progress(value=0).style("""
                        width: 100%;
                        height: 4px;
                        border-radius: 2px;
                        background: #2A2A2A;
                        margin-bottom: 24px;
                    """)
                    progress_bar.props("color=#1DB954")
                    progress_bar.visible = False
                    
                    # Status Log
                    ui.label("Activity Log").style("""
                        font-size: 16px;
                        font-weight: 700;
                        color: #FFFFFF;
                        margin-bottom: 12px;
                    """)
                    
                    # Log container with Spotify dark theme
                    log_container = ui.column().style("""
                        background: #121212;
                        border-radius: 4px;
                        padding: 16px;
                        min-height: 300px;
                        max-height: 400px;
                        overflow-y: auto;
                        border: 1px solid #2A2A2A;
                        width: 100%;
                        max-width: 100%;
                        box-sizing: border-box;
                    """)
                    
                    # Custom log class
                    class SpotifyLog:
                        def __init__(self, container):
                            self.container = container
                            self.messages = []
                        
                        def push(self, message: str):
                            with self.container:
                                # Determine color based on message type
                                text_color = "#B3B3B3"
                                if "ERROR" in message:
                                    text_color = "#E22134"
                                elif "Complete" in message or "Finished" in message or "✓" in message:
                                    text_color = "#1DB954"
                                
                                msg = ui.label(message).style(f"""
                                    color: {text_color};
                                    font-size: 13px;
                                    line-height: 1.6;
                                    font-family: 'SF Mono', Monaco, monospace;
                                    margin-bottom: 8px;
                                    padding: 8px 12px;
                                    background: #1A1A1A;
                                    border-radius: 4px;
                                    border-left: 3px solid {text_color};
                                """)
                                self.messages.append(msg)
                        
                        def clear(self):
                            for msg in self.messages:
                                try:
                                    msg.delete()
                                except:
                                    pass
                            self.messages = []
                    
                    log = SpotifyLog(log_container)
                    
                    # Audio player and download section
                    audio_player = ui.audio("").style("width: 100%; margin-top: 24px;")
                    audio_player.visible = False
                    
                    download_btn = ui.button("Download MP3").style("""
                        background: #1A1A1A;
                        color: #535353;
                        border-radius: 500px;
                        padding: 12px 24px;
                        font-weight: 700;
                        font-size: 14px;
                        width: 100%;
                        margin-top: 16px;
                        border: 1px solid #2A2A2A;
                        cursor: not-allowed;
                    """)
                    download_btn.disable()
                    
                    def enable_download_btn():
                        download_btn.enable()
                        download_btn.style("""
                            background: #2A2A2A;
                            color: #FFFFFF;
                            border: 1px solid #3A3A3A;
                            cursor: pointer;
                        """)
                        download_btn.on("mouseenter", lambda: download_btn.style("background: #3A3A3A;"))
                        download_btn.on("mouseleave", lambda: download_btn.style("background: #2A2A2A;"))
                    
                    def disable_download_btn():
                        download_btn.disable()
                        download_btn.style("""
                            background: #1A1A1A;
                            color: #535353;
                            border: 1px solid #2A2A2A;
                            cursor: not-allowed;
                        """)
    
    # Event handlers
    async def on_generate():
        """Handle generate button click."""
        if director.is_generating:
            ui.notify("Generation already in progress!", type="info")
            return
        
        try:
            # Disable button and show progress
            generate_btn.disable()
            generate_btn.style("background: #535353; cursor: not-allowed;")
            progress_bar.visible = True
            audio_player.visible = False
            disable_download_btn()
            log.clear()
            
            # Get script from textarea
            script = script_textarea.value.strip()
            if not script:
                ui.notify("Please enter a video script in the textarea", type="warning")
                return
            
            log.push("Parsing script into music plan...")
            
            # Parse script into music plan
            plan = await director.parse_script(script)
            log.push(f"✓ Plan loaded: {len(plan)} sections")
            for section in plan:
                log.push(f"  - {section['vibe']}: {section['duration']}s ({section.get('description', 'N/A')})")
            
            # Generate track using Lyria API
            output_path = await director.generate_track(
                plan,
                progress_bar,
                status_label,
                log
            )
            
            # Show audio player and enable download button
            audio_player.source = f"/static/{output_path}"
            audio_player.visible = True
            enable_download_btn()
            
            # Set up download button handler
            download_btn.on("click", lambda: ui.download(output_path))
            
            ui.notify("Music generated successfully!", type="positive")
            
        except Exception as e:
            ui.notify(f"Error: {str(e)}", type="negative")
            log.push(f"ERROR: {str(e)}")
        finally:
            generate_btn.enable()
            generate_btn.style("background: #1DB954; cursor: pointer;")
    
    generate_btn.on("click", on_generate)
    
    # Serve static files (for audio playback)
    # This allows the audio player to access the generated MP3 file
    static_dir = Path(__file__).parent.absolute()
    app.add_static_files("/static", static_dir)


if __name__ in {"__main__", "__mp_main__"}:
    # Check for API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("WARNING: GOOGLE_API_KEY environment variable not set!")
        print("Please set it before running: export GOOGLE_API_KEY=your_key_here")
    
    ui.run(
        title="VibeScorer",
        port=8080,
        show=True,
        reload=False
    )

