import pyttsx3
import json
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import ollama

engine = pyttsx3.init("espeak")

engine.setProperty("voice", "gmw/en-us-nyc")

engine.setProperty("rate", 160)
engine.setProperty("volume", 1.0)


def speak(text):
    engine.say(text)
    engine.runAndWait()

# Load the speech recognition model
MODEL_PATH = "../vosk-model-small-en-us-0.15"
SAMPLE_RATE = 16000

model = Model(MODEL_PATH)
recognizer = KaldiRecognizer(model, SAMPLE_RATE)

# Queue for microphone audio
audio_queue = queue.Queue()


def audio_callback(indata, frames, time, status):
    if status:
        print("Audio status:", status)

    audio_queue.put(bytes(indata))


def listen():
    # Clear any leftover audio
    while not audio_queue.empty():
        audio_queue.get_nowait()

    print("Listening... Speak now.")

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=8000,
        dtype="int16",
        channels=1,
        callback=audio_callback
    ):
        while True:
            data = audio_queue.get()

            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").strip()

                if text:
                    print("You:", text)
                    return text


def think(text):
    response = ollama.chat(
        model="gemma3:1b",
        messages=[
            {
                "role": "system",
                "content": "You are a local voice assistant inside a robot. "
                   "Respond naturally and conversationally. "
                   "Keep answers concise, usually one or two sentences. "
                   "Never describe the user's speech as a sound to analyze."
            },
            {"role": "user", "content": text}
        ]
    )
    return response.message.content

if __name__ == "__main__":
    while True:
        try:
            text = listen()

            if text.lower() in ("exit", "quit", "stop"):
                print("Stopping speech recognition.")
                break
            else:
                response = think(text)
                print("AI:", response)
                speak(response)

        except KeyboardInterrupt:
            print("\nStopped.")
            break