import os
import threading
import wave
import numpy as np
import config

try:
    import sounddevice as sd
except ImportError:
    sd = None

SOUND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Sword Art Online Sound FX")
SAMPLE_RATE = 48000

#Which sound file plays for each menu event
MENU_SOUNDS = {
    "open": "EnterMenu.wav",
    "close": "ExitMenu.wav",
    "hover": "MenuTick.wav",
    "select": "ConfirmSound.wav",
    "back": "BackSound.wav",
}


#Read a 16-bit WAV file as stereo float samples (-1 to 1) at SAMPLE_RATE
def load_wav(path):
    with wave.open(path, "rb") as f:
        channels = f.getnchannels()
        rate = f.getframerate()
        if f.getsampwidth() != 2:
            raise ValueError(f"{path} isn't 16-bit")
        data = np.frombuffer(f.readframes(f.getnframes()), np.int16)
    samples = data.reshape(-1, channels).astype(np.float32) / 32768
    if channels == 1:
        samples = np.repeat(samples, 2, axis=1)
    samples = samples[:, :2]
    if rate != SAMPLE_RATE:
        length = int(len(samples) * SAMPLE_RATE / rate)
        old = np.linspace(0, 1, len(samples))
        new = np.linspace(0, 1, length)
        samples = np.stack([np.interp(new, old, samples[:, c]) for c in range(2)], axis=1).astype(np.float32)
    return samples


#Plays short sound effects without waiting for them. Several can play at once.
#If there's no audio device or a file is missing, those sounds are just skipped
class SoundPlayer:
    def __init__(self, sounds=MENU_SOUNDS):
        self.sounds = {}
        self.playing = []  #[samples, position] for each sound still playing
        self.lock = threading.Lock()
        self.stream = None
        if sd is None or not config.SOUND_EFFECTS:
            return

        for event, filename in sounds.items():
            try:
                self.sounds[event] = load_wav(os.path.join(SOUND_DIR, filename)) * config.SOUND_VOLUME
            except (OSError, ValueError, wave.Error) as error:
                print("Couldn't load sound:", error)

        try:
            self.stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=2, dtype="float32", callback=self.mix)
            self.stream.start()
        except Exception as error:
            print("Sound is off, no audio output:", error)
            self.stream = None

    def play(self, event):
        if self.stream is None or event not in self.sounds:
            return
        with self.lock:
            self.playing.append([self.sounds[event], 0])

    #The audio device calls this from its own thread whenever it needs more samples
    def mix(self, outdata, frames, time_info, status):
        outdata.fill(0)
        with self.lock:
            for sound in self.playing:
                samples, position = sound
                chunk = samples[position:position + frames]
                outdata[:len(chunk)] += chunk
                sound[1] += frames
            self.playing = [sound for sound in self.playing if sound[1] < len(sound[0])]
        np.clip(outdata, -1, 1, out=outdata)

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
