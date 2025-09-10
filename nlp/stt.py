import whisper

model = whisper.load_model("tiny")

def transcribe(audio_path):
    return model.transcribe(audio_path)["text"]
