from pydub import AudioSegment, silence

def detect_silence(audio_path, min_silence_len=1000, silence_thresh=-40):
    audio = AudioSegment.from_file(audio_path)

    # Detect silent segments in the audio file.
    # audio            -> the loaded audio segment (pydub.AudioSegment)
    # min_silence_len  -> minimum length (in ms) for a silent segment to be considered valid
    # silence_thresh   -> loudness threshold (in dBFS); audio quieter than this is "silence"
    return silence.detect_silence(audio, min_silence_len, silence_thresh)
